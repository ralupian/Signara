"""
End-to-end processing pipeline.

Key architectural change from V4: expensive per-pixel stages (blur,
CLAHE, adaptive threshold, morphological reconstruction) run once on a
resolution-capped "working copy" (see image_io.MAX_WORKING_DIMENSION),
never on the full original image. The resulting mask is then upscaled
directly to the user's requested output resolution in a single resize.
This means:
  - large phone/scanner photos can't exhaust memory or freeze the UI
    during the heavy stages (Large Image Safety, spec #21),
  - "important extraction/reconstruction happens before final
    downsampling/upscaling" (spec #13),
  - 1x output can still be full original resolution -- we never
    permanently downgrade the user's source image, only the *working*
    copy used for analysis.

INK_COLOR is intentionally a very dark near-black (not pure #000000) to
avoid harsh pure-black-on-pure-white output, matching V4's original
choice.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field

import time

from . import image_io, perspective, ink_mask, thicken, crop, stroke_width, vectorize
from .presets import PipelineParams

INK_COLOR = (5, 5, 5)  # BGR

# Maximum ORIGINAL x SCALE output pixel count (V6.2 fix): output_scale
# is applied to the full original resolution, not the capped working
# copy -- a 12000x12000 input (allowed by MAX_INPUT_DIMENSION alone) at
# 4x would be 48000x48000 = ~2.3 billion pixels, several GB of raw
# buffer. This is a hard ceiling process_image enforces itself
# (defense in depth), regardless of what the UI does or doesn't expose.
MAX_OUTPUT_PIXELS = 80_000_000  # ~80MP, e.g. a 12000x6000 image at 1x, or 4000x4000 at 4x


class ProcessingCancelled(Exception):
    """Raised internally by process_image() when a CancellationToken is set mid-run."""


class CancellationToken:
    """
    Cooperative cancellation (V6.2 fix): wait()-with-timeout on a QThread
    does not stop the thread's Python code from continuing to run past
    the timeout -- it only bounds how long the CALLER waits. This token
    lets process_image() check, at each real stage boundary, whether it
    should stop doing further work, so cancellation actually stops CPU
    work instead of merely being ignored once it's requested.
    """

    def __init__(self):
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled


@dataclass
class ProcessingResult:
    image: np.ndarray               # BGR (white bg) or BGRA (transparent)
    mask_confidence: float
    perspective_applied: bool
    perspective_confidence: float
    warnings: list[str] = field(default_factory=list)
    # Quality Report (spec #48): separate named indicators instead of one
    # misleading confidence number. Values are 0..1 heuristics, labeled
    # as such in the UI -- never presented as measured ground truth.
    quality: dict[str, float] = field(default_factory=dict)
    # Benchmark Mode (spec #52): per-stage wall-clock milliseconds, only
    # populated when process_image(..., benchmark=True) is used. Empty
    # dict otherwise -- this is deliberately not measured on every run,
    # since perf_counter() calls plus dict bookkeeping are a real (if
    # small) cost that shouldn't run on every slider drag.
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    # V6.1: raw ink coverage fraction, surfaced so the UI/tests can
    # distinguish "nothing detected" from "low confidence but something
    # is there" without re-deriving it from `image`.
    ink_ratio: float = 0.0

    @property
    def overall_confidence(self) -> float:
        if self.perspective_applied:
            return float(min(self.mask_confidence, self.perspective_confidence))
        return float(self.mask_confidence)

    @property
    def detection_state(self) -> str:
        """
        Explicit detection state (spec review V6.1 #3/#9): a single
        confidence percentage can't distinguish "there is genuinely no
        signature here" from "there's a signature but we're not sure
        about it" -- e.g. a blank page and a hard-to-read faint
        signature could otherwise land on similar-looking scores. This
        gives the UI an explicit state to branch on instead of eyeballing
        a percentage.
        """
        if self.ink_ratio < 0.0005 or self.mask_confidence < 0.15:
            return "NO_SIGNATURE"
        if self.mask_confidence < 0.45:
            return "LOW_CONFIDENCE"
        if self.mask_confidence < 0.75:
            return "SIGNATURE_DETECTED"
        return "HIGH_CONFIDENCE"

    @property
    def overall_label(self) -> str:
        if self.detection_state == "NO_SIGNATURE":
            return "No Signature Detected"
        score = self.overall_confidence
        if score >= 0.75:
            return "Excellent"
        if score >= 0.5:
            return "Good"
        return "Review Recommended"


def _resolve_ink_color(params: PipelineParams, estimated_bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    """Resolve the Ink Appearance setting (spec #6) to a concrete BGR color."""
    if params.ink_appearance == "natural":
        return estimated_bgr
    if params.ink_appearance == "custom" and params.ink_color_bgr is not None:
        return params.ink_color_bgr
    return INK_COLOR


def _composite(alpha: np.ndarray, transparent: bool, ink_color: tuple[int, int, int] = INK_COLOR) -> np.ndarray:
    """Blend `ink_color` over the requested background using `alpha` (0-255 float/uint8) as coverage."""
    a = alpha.astype(np.float32) / 255.0
    if transparent:
        h, w = alpha.shape
        out = np.zeros((h, w, 4), np.uint8)
        out[:, :, 0] = ink_color[0]
        out[:, :, 1] = ink_color[1]
        out[:, :, 2] = ink_color[2]
        out[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
        return out

    ink = np.array(ink_color, np.float32)
    white = np.array((255.0, 255.0, 255.0), np.float32)
    out = (ink[None, None, :] * a[:, :, None] + white[None, None, :] * (1 - a[:, :, None]))
    return np.clip(out, 0, 255).astype(np.uint8)


def process_image(
    original_bgr: np.ndarray,
    params: PipelineParams,
    benchmark: bool = False,
    cancel_token: CancellationToken | None = None,
) -> ProcessingResult:
    warnings: list[str] = []
    img = original_bgr

    def _check_cancelled():
        if cancel_token is not None and cancel_token.is_cancelled():
            raise ProcessingCancelled()

    perspective_applied = False
    perspective_confidence = 0.0

    timings: dict[str, float] = {}
    _t_start = time.perf_counter() if benchmark else 0.0
    _t_last = _t_start

    def _mark(stage: str):
        nonlocal _t_last
        if not benchmark:
            return
        now = time.perf_counter()
        timings[stage] = round((now - _t_last) * 1000.0, 2)
        _t_last = now

    # Output-pixel safety ceiling (V6.2 fix): output_scale is applied to
    # the full ORIGINAL resolution, independent of the working-copy cap
    # below, so a large original at a high scale needs its own guard.
    # Clamp rather than crash -- and tell the user why, rather than
    # silently giving them a smaller image than requested.
    h_orig, w_orig = original_bgr.shape[:2]
    requested_scale = max(1, min(4, int(params.output_scale)))
    if requested_scale != params.output_scale:
        import dataclasses
        params = dataclasses.replace(params, output_scale=requested_scale)
    projected_pixels = (h_orig * requested_scale) * (w_orig * requested_scale)
    if projected_pixels > MAX_OUTPUT_PIXELS:
        import dataclasses
        import math
        max_scale = math.sqrt(MAX_OUTPUT_PIXELS / max(1, h_orig * w_orig))
        safe_scale = max(1, int(max_scale))
        if safe_scale != params.output_scale:
            warnings.append(
                f"Requested output resolution ({requested_scale}x) would exceed a safe memory "
                f"limit for this image size -- reduced to {safe_scale}x."
            )
            params = dataclasses.replace(params, output_scale=safe_scale)

    _check_cancelled()

    if params.apply_perspective:
        working, wscale = image_io.make_working_copy(img)
        detection = perspective.detect_document_quad(working)
        perspective_confidence = detection.confidence
        if detection.quad is not None:
            # Rescale the quad from working-copy coordinates back to the
            # full-resolution original before warping, so we never warp
            # a downscaled copy.
            full_quad = detection.quad / wscale
            img = perspective.warp_to_quad(img, full_quad)
            perspective_applied = True
        else:
            warnings.append(
                f"Perspective correction skipped (confidence {detection.confidence:.0%} "
                f"below threshold) -- image used as-is to avoid warping a good signature."
            )
    _mark("perspective")
    _check_cancelled()

    h0, w0 = img.shape[:2]
    working, wscale = image_io.make_working_copy(img)

    mask_result = ink_mask.build_ink_mask(working, sensitivity=params.sensitivity)
    _mark("ink_probability_and_mask")
    _check_cancelled()
    pre_reinforce_ink_px = int(np.count_nonzero(mask_result.mask))
    mask = ink_mask.remove_small_noise(mask_result.mask, strength=params.noise_removal)
    post_noise_removal_ink_px = int(np.count_nonzero(mask))
    _mark("noise_removal")
    _check_cancelled()

    # Adaptive stroke width (spec #11): estimate once from the
    # noise-cleaned mask and reuse for reinforcement, rather than letting
    # reinforce_strokes recompute (and potentially re-measure a
    # pre-cleanup mask still containing noise specks that would skew the
    # estimate).
    width_estimate = stroke_width.estimate_stroke_width(mask)
    mask = thicken.reinforce_strokes(mask, params.strength, stroke_width_median=width_estimate.median_width)
    _mark("stroke_reinforcement")
    _check_cancelled()

    ink_color = _resolve_ink_color(params, mask_result.ink_color_bgr or INK_COLOR)

    if not mask_result.plausible:
        warnings.append(
            "This image doesn't look like it contains handwriting (looks like noise or texture) -- "
            "no signature was extracted. If this is a real signature, try Faint Ink or increase sensitivity."
        )
    elif mask_result.confidence < 0.45:
        warnings.append(
            "Automatic cleanup confidence is low. Review the result before exporting."
        )
    if mask_result.ink_ratio < 0.0005:
        warnings.append("Very little ink was detected -- check that the signature is visible and try Faint Ink preset.")

    final_w = max(1, int(round(w0 * params.output_scale)))
    final_h = max(1, int(round(h0 * params.output_scale)))

    # Single upscale from working-resolution mask straight to the final
    # output size. INTER_CUBIC on a binary mask followed by a light blur
    # gives smooth, anti-aliased stroke edges instead of jagged pixel
    # steps (spec #9), and is far cheaper than running the full pipeline
    # at output resolution.
    alpha = cv2.resize(mask, (final_w, final_h), interpolation=cv2.INTER_CUBIC)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    _mark("edge_refinement_and_upscale")
    _check_cancelled()

    if params.crop:
        working_h = working.shape[0]
        pad_ratio = final_h / max(1, working_h)
        final_padding = max(4, int(round(params.padding * pad_ratio)))
        alpha, _ = crop.crop_to_content(alpha, alpha, padding=final_padding)
        if alpha.size == 0 or not np.any(alpha):
            warnings.append("No signature content detected -- crop skipped, showing full frame.")
            alpha = cv2.resize(mask, (final_w, final_h), interpolation=cv2.INTER_CUBIC)
            alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    _mark("crop")

    result_img = _composite(alpha, params.transparent, ink_color)
    _mark("composite")

    # Quality Report (spec #48): separate, honestly-labeled heuristic
    # indicators instead of a single number standing in for "how good is
    # this". None of these are ground-truth measurements -- they're
    # derived from the same signals process_image already computed.
    detection_score = np.clip(mask_result.confidence, 0.0, 1.0)
    background_score = np.clip(1.0 - min(1.0, mask_result.ink_ratio / 0.35), 0.0, 1.0) \
        if mask_result.ink_ratio > 0.03 else 1.0
    # Stroke preservation: did noise removal + reinforcement keep the
    # bulk of the originally-detected ink, or did it strip most of it
    # away? A large drop signals stroke loss, not "good cleanup".
    if pre_reinforce_ink_px > 0:
        stroke_preservation_score = float(np.clip(post_noise_removal_ink_px / pre_reinforce_ink_px, 0.0, 1.0))
    else:
        stroke_preservation_score = 0.0
    perspective_score = perspective_confidence if params.apply_perspective else 1.0

    quality = {
        "detection": float(detection_score),
        "background_separation": float(background_score),
        "stroke_preservation": float(stroke_preservation_score),
        "perspective": float(perspective_score),
    }

    if stroke_preservation_score < 0.5 and pre_reinforce_ink_px > 50:
        warnings.append(
            "Noise removal may have stripped a significant amount of the detected ink -- "
            "try lowering Noise removal or using the Faint Ink preset."
        )

    if benchmark:
        timings["total"] = round((time.perf_counter() - _t_start) * 1000.0, 2)

    return ProcessingResult(
        image=result_img,
        mask_confidence=mask_result.confidence,
        perspective_applied=perspective_applied,
        perspective_confidence=perspective_confidence,
        warnings=warnings,
        quality=quality,
        stage_timings_ms=timings,
        ink_ratio=mask_result.ink_ratio,
    )


def auto_params(original_bgr: np.ndarray) -> PipelineParams:
    """
    Estimate reasonable starting parameters automatically (spec #15 Auto
    Mode) -- this only picks a starting preset-like config, it does not
    skip the confidence checks in process_image.

    V6.1: delegates to the same shared `analysis.analyze_image()` that
    `presets.recommend_preset()` uses, and returns that EXACT preset's
    parameters (via `presets.PRESETS`) rather than a separately-tuned
    sensitivity/perspective guess. Previously this function ran its own
    independent brightness/contrast classifier with different thresholds
    than recommend_preset()'s -- meaning "Auto Clean" and the "Recommended:
    X" banner shown for the same photo could silently disagree about what
    kind of image it was. They now always agree, by construction: this
    literally returns a copy of the preset the banner names.
    """
    import dataclasses
    from . import analysis
    from .presets import PRESETS

    result = analysis.analyze_image(original_bgr)
    base = PRESETS.get(result.recommended_preset)
    if base is None:  # pragma: no cover -- defensive; PRESETS always has this key
        return PipelineParams()
    return dataclasses.replace(base)


@dataclass
class SvgExportResult:
    svg: str
    warnings: list[str] = field(default_factory=list)
    contour_count: int = 0


def process_image_svg(
    original_bgr: np.ndarray,
    params: PipelineParams,
    simplify_epsilon: float = 1.6,
) -> SvgExportResult:
    """
    SVG export (spec #31): clean mask -> contours -> curve simplification
    -> Bezier fitting -> SVG (see src/vectorize.py for the pipeline
    itself). Reuses process_image() end-to-end (forcing transparent=True
    internally regardless of the caller's setting) rather than
    re-implementing crop/composite/ink-color-resolution a second time --
    the traced mask is the exact same alpha channel the raster PNG
    export would produce, just thresholded to binary and vectorized
    instead of rasterized.
    """
    import dataclasses

    forced_params = dataclasses.replace(params, transparent=True)
    result = process_image(original_bgr, forced_params)

    alpha_channel = result.image[:, :, 3]
    binary_mask = (alpha_channel > 127).astype(np.uint8) * 255

    ys, xs = np.where(alpha_channel > 10)
    if len(xs) > 0:
        ink_color = tuple(int(c) for c in result.image[ys[0], xs[0], :3])
    else:
        ink_color = INK_COLOR

    canvas_size = (alpha_channel.shape[1], alpha_channel.shape[0])
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    svg_text = vectorize.mask_to_svg(binary_mask, ink_color, canvas_size, simplify_epsilon)

    warnings = list(result.warnings)
    if len(contours) == 0:
        warnings.append("No traceable shapes found -- the exported SVG will be empty.")
    elif len(contours) > 400:
        warnings.append(
            f"{len(contours)} separate shapes traced -- this is unusually high and may "
            f"indicate noisy/textured input; consider a higher Noise removal setting first."
        )

    return SvgExportResult(svg=svg_text, warnings=warnings, contour_count=len(contours))
