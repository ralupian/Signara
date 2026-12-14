"""
Ink-vs-paper mask estimation, faint-stroke recovery, and confidence
scoring.

This is the core rewrite of V4's extract_signature(). The most important
change is *how* faint ink is handled.

V4's approach: bitwise_and(global_threshold, adaptive_threshold), then
morphology, then keep connected components above a fixed pixel-count
floor. Any stroke pixel that fails either threshold is gone -- there is no
mechanism to recover a faint stroke that's connected to strong ink but
individually falls under the cutoff. This directly causes the "faint
signature loses strokes" failure the spec calls out.

This version instead builds two ink-likelihood masks at different
strictness:
  - STRONG mask: high-confidence ink pixels (conservative threshold).
  - CANDIDATE mask: a much more permissive threshold that also catches
    faint/weak ink -- and paper texture/noise.

Faint strokes are recovered with morphological reconstruction by
dilation: strong-mask components are grown, one dilation step at a time,
but every growth step is clipped to the candidate mask. This lets a weak
stroke get pulled in *only if it is spatially continuous with a strong
stroke*, which is structurally exactly what "recover faint ink that
belongs to the signature" means, while isolated texture/noise specks in
the candidate mask (not touching any strong component) are never
included. This is the standard grayscale/binary reconstruction technique,
not a heuristic dilation blob.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class InkMaskResult:
    mask: np.ndarray            # uint8, 0/255, ink=255
    confidence: float           # 0..1 rough estimate of segmentation confidence
    ink_ratio: float            # fraction of pixels classified as ink
    probability: np.ndarray | None = None   # float32 HxW, 0..1 ink-likelihood (V5.1)
    ink_color_bgr: tuple[int, int, int] | None = None  # median original color of ink pixels
    plausible: bool = True      # False when the signature-plausibility gate rejected the input as noise-like (V6.1)


def _illumination_normalize(gray: np.ndarray) -> np.ndarray:
    """
    Estimate and divide out uneven illumination/background shading
    (shadows, gradients, yellowed paper), then equalize local contrast.
    """
    # Background estimate via a very large blur -- large enough to not
    # pick up individual strokes, only slow lighting/paper variation.
    sigma = max(15, min(gray.shape) // 12)
    background = cv2.GaussianBlur(gray, (0, 0), sigma)
    normalized = cv2.divide(gray, background, scale=255)
    normalized = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(normalized)
    return normalized


def _reconstruct_by_dilation(marker: np.ndarray, mask: np.ndarray, max_iters: int = 40) -> np.ndarray:
    """
    Binary morphological reconstruction: grow `marker` outward, at each
    step clipping to `mask`, until it stops changing (or max_iters is
    hit as a safety bound on pathological inputs).

    This is what lets a faint stroke pixel get included: it must be
    reachable from a strong-ink pixel by a path that stays inside the
    permissive candidate mask the whole way -- i.e. it must be
    structurally continuous with confirmed ink, not just present
    somewhere in the frame.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    current = marker.copy()
    for _ in range(max_iters):
        grown = cv2.dilate(current, kernel)
        grown = cv2.bitwise_and(grown, mask)
        if np.array_equal(grown, current):
            break
        current = grown
    return current


def build_ink_probability(src_bgr: np.ndarray, normalized: np.ndarray | None = None) -> np.ndarray:
    """
    Build a soft ink-likelihood map (float32, 0..1) instead of an
    immediate binary decision (spec #5).

    This is a genuine confidence surface, not a re-labeled threshold: it
    blends three independent signals so a pixel can be "probably ink"
    even if no single signal alone would cross a hard cutoff --

      - background-relative darkness (illumination-normalized luminance),
      - local contrast (difference-of-Gaussians -- ink has a sharp edge
        against paper; uniform paper texture/shading does not),
      - local adaptive-threshold agreement (catches ink under uneven
        lighting that a single global cutoff would miss).

    Kept as a float map through as much of the pipeline as practical
    (confidence scoring, the evidence map, color-aware ink estimation)
    rather than collapsing to INK/NOT-INK immediately, per spec #5/#10.
    """
    if normalized is None:
        gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY) if src_bgr.ndim == 3 else src_bgr
        normalized = _illumination_normalize(gray)

    darkness = (255.0 - normalized.astype(np.float32)) / 255.0

    blur_fine = cv2.GaussianBlur(normalized, (0, 0), 1.1)
    blur_coarse = cv2.GaussianBlur(normalized, (0, 0), 8.0)
    local_contrast = cv2.absdiff(blur_fine, blur_coarse).astype(np.float32)
    lc_max = float(local_contrast.max())
    local_contrast = local_contrast / lc_max if lc_max > 1e-6 else local_contrast

    adaptive = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 6
    ).astype(np.float32) / 255.0

    probability = 0.5 * darkness + 0.25 * local_contrast + 0.25 * adaptive
    return np.clip(probability, 0.0, 1.0).astype(np.float32)


def estimate_ink_color(src_bgr: np.ndarray, mask: np.ndarray) -> tuple[int, int, int]:
    """
    Median BGR color of the original (un-normalized) image under `mask`,
    for "Natural Ink Color" export (spec #6): preserves blue ballpoint,
    gray pencil, etc. instead of forcing pure black. Falls back to a
    near-black default if the mask is empty.
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return (5, 5, 5)
    pixels = src_bgr[ys, xs].astype(np.float32)
    median = np.median(pixels, axis=0)
    # Ink is rarely lighter than mid-gray; guard against a degenerate
    # near-white median (e.g. mask leaked onto paper) by darkening it
    # toward black rather than exporting near-invisible "ink".
    if median.mean() > 200:
        median *= 0.4
    return tuple(int(round(c)) for c in median)


def build_ink_mask(src_bgr: np.ndarray, sensitivity: int = 150) -> InkMaskResult:
    """
    Produce a binary ink mask using multiple signals (global + local
    thresholding of an illumination-normalized image, plus the soft ink
    probability map) combined with faint-stroke recovery via
    morphological reconstruction.

    `sensitivity` (roughly 80-220) shifts the strong-ink threshold;
    higher values classify more pixels as ink (good for faint signatures),
    lower values are stricter (good for already-bold, high-contrast ink).
    """
    gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
    normalized = _illumination_normalize(gray)
    probability = build_ink_probability(src_bgr, normalized)

    # STRONG mask: conservative -- pixels we're confident are ink.
    # Combines a global cutoff (tied to user sensitivity) with local
    # adaptive thresholding so it works across mixed lighting.
    strong_global = cv2.threshold(normalized, sensitivity, 255, cv2.THRESH_BINARY_INV)[1]
    strong_local = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 7
    )
    strong_mask = cv2.bitwise_and(strong_global, strong_local)

    # CANDIDATE mask: permissive -- catches faint/weak ink and, inevitably,
    # some paper texture and noise. This is filtered down below by
    # requiring connectivity to strong_mask.
    candidate_global = cv2.threshold(
        normalized, min(245, sensitivity + 45), 255, cv2.THRESH_BINARY_INV
    )[1]
    candidate_local = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 4
    )
    candidate_mask = cv2.bitwise_or(candidate_global, candidate_local)
    # Widen the candidate mask with the probability map too (spec #5/#9):
    # a pixel with moderate-to-high combined probability should be an
    # eligible faint-stroke *candidate* even on images/colors where the
    # grayscale threshold pair alone under-detects (e.g. desaturated blue
    # ink, gray pencil) -- it still only survives into the final mask if
    # reconstruction finds it connected to confirmed (strong) ink.
    probability_candidate = (probability >= 0.32).astype(np.uint8) * 255
    candidate_mask = cv2.bitwise_or(candidate_mask, probability_candidate)
    # Candidate must be a superset of strong by construction; enforce it
    # in case of edge-case threshold ordering.
    candidate_mask = cv2.bitwise_or(candidate_mask, strong_mask)

    # ORIGINAL EVIDENCE MAP (spec #10): pixels the probability map is
    # highly confident about are treated as protected evidence -- they
    # are folded into the reconstruction marker directly so a legitimate
    # but narrow/high-confidence stroke can't be lost purely because the
    # two hard-threshold masks (tuned for the common case) both missed it.
    evidence_mask = (probability >= 0.62).astype(np.uint8) * 255
    strong_mask = cv2.bitwise_or(strong_mask, cv2.bitwise_and(evidence_mask, candidate_mask))

    recovered_mask = _reconstruct_by_dilation(strong_mask, candidate_mask)

    # Remove only LITERAL 1-pixel specks via connected-component area,
    # not a morphological open (V6 used `MORPH_OPEN` with a 2x2 kernel
    # here, unconditionally, regardless of the user's Noise removal
    # setting). A 2x2 open erodes-then-dilates, which fully deletes any
    # component narrower than 2px in some direction -- exactly a thin
    # pen stroke, a flourish tail, or a small 'i'/'j' dot, i.e. the
    # content spec #9 explicitly requires preserving. This keeps
    # anything 2px or larger and only drops true single-pixel noise.
    n_speck, speck_labels, speck_stats, _ = cv2.connectedComponentsWithStats(recovered_mask, 8)
    denoised = np.zeros_like(recovered_mask)
    for i in range(1, n_speck):
        if speck_stats[i, cv2.CC_STAT_AREA] >= 2:
            denoised[speck_labels == i] = 255

    ink_ratio = float(np.count_nonzero(denoised)) / denoised.size

    # Signature plausibility gate: random sensor/JPEG noise across an
    # otherwise-uniform background can pass BOTH the strong and
    # candidate thresholds in enough scattered locations to survive
    # reconstruction as thousands of tiny, mutually-adjacent specks that
    # collectively cover a large fraction of the frame -- without ever
    # forming anything resembling an actual connected pen stroke. Real
    # handwriting, even faint or fragmented, always has *some*
    # components of real size (a stroke segment, a loop, an underline);
    # wall-to-wall tiny fragments with no component of meaningful size
    # is the fingerprint of texture/noise, not ink, so it's rejected
    # here rather than confidently "cleaned" into a fake signature.
    n_components, comp_labels, stats, _ = cv2.connectedComponentsWithStats(denoised, 8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n_components > 1 else np.array([], dtype=np.int32)
    significant_areas = areas[areas >= 8]
    max_component_area = int(areas.max()) if areas.size else 0
    avg_significant_area = float(significant_areas.mean()) if significant_areas.size else 0.0

    noise_like = (
        ink_ratio > 0.02
        and len(significant_areas) >= 20
        and max_component_area < 800
        and avg_significant_area < 100
        # Significant components per 1000 ink pixels: real handwriting
        # (measured across clean/faint/shadowed synthetic signatures)
        # sits at roughly 0.6-2.2; random noise sits at roughly 25 --
        # more than 10x higher, because noise produces vastly more,
        # vastly smaller components for the same amount of "ink" than
        # actual connected pen strokes do. This ratio is the most
        # reliable single signal found during testing; the area/count
        # checks above are a coarse pre-filter, this is the deciding one.
        and (len(significant_areas) / max(1, int(np.count_nonzero(denoised)))) * 1000.0 > 8.0
    )
    if noise_like:
        denoised = np.zeros_like(denoised)
        ink_ratio = 0.0
        n_components, comp_labels, stats, _ = cv2.connectedComponentsWithStats(denoised, 8)

    # Confidence: an explicit near-zero floor for near-empty results
    # (spec #48's "quality report should never present false
    # precision") -- rather than the geometry-based heuristic below,
    # which is only meaningful once there IS some ink to describe.
    # Previously this heuristic's "ink ratio close to a typical 3%"
    # term gave a BLANK page (ink_ratio == 0) a high score just for
    # being numerically close to 0.03, producing the exact "62%
    # confidence, Good, on a blank white image" bug this fixes.
    if noise_like:
        confidence = 0.05
    elif not np.any(denoised) or ink_ratio < 0.0005:
        confidence = 0.0
    else:
        significant = len(significant_areas)
        ratio_score = np.clip(1.0 - abs(ink_ratio - 0.03) / 0.15, 0.0, 1.0)
        component_score = np.clip(1.0 - max(0, significant - 60) / 200.0, 0.2, 1.0)
        probability_score = float(np.mean(probability[denoised > 0]))
        confidence = float(0.4 * ratio_score + 0.3 * component_score + 0.3 * probability_score)

    ink_color = estimate_ink_color(src_bgr, denoised)

    return InkMaskResult(
        mask=denoised,
        confidence=confidence,
        ink_ratio=ink_ratio,
        probability=probability,
        ink_color_bgr=ink_color,
        plausible=not noise_like,
    )


def remove_small_noise(mask: np.ndarray, strength: int = 1, min_component_px: int | None = None) -> np.ndarray:
    """
    Drop connected components below a size floor. Unlike V4 (fixed
    `mask.size // 220000`), the base floor here is small and applied only
    to components that were *not* recoverable via reconstruction (i.e.
    this runs after faint-stroke recovery, not instead of it), so it
    mainly catches genuine dust/noise rather than weak strokes.

    `strength` (0-5, from the UI's "Noise removal" control) scales the
    floor: 0 disables component filtering entirely (useful when a
    signature is made of many small, deliberately disconnected marks),
    higher values are more aggressive about dropping small specks.
    """
    strength = max(0, min(5, int(strength)))
    if strength == 0:
        return mask
    if min_component_px is None:
        base = max(4, mask.size // 900000)
        min_component_px = base * strength
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_component_px:
            clean[labels == i] = 255
    return clean
