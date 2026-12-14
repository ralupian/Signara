"""
Quality presets.

Per spec #19: presets are the central UX feature, not "Weak / Medium /
Strong" -- each one represents a real-world scenario (the paper/ink/
capture condition the user actually has), with parameters tuned for that
scenario's specific failure mode. "Custom" exposes the same underlying
parameters for manual control; it is not a separate code path.
"""

from __future__ import annotations

from dataclasses import dataclass
from .thicken import StrokeStrength


@dataclass
class PipelineParams:
    sensitivity: int = 150          # 80-220, higher = more permissive ink threshold
    strength: StrokeStrength = StrokeStrength.MEDIUM
    noise_removal: int = 1          # 0-5
    apply_perspective: bool = True
    crop: bool = True
    padding: int = 32
    transparent: bool = False
    output_scale: int = 1           # 1x/2x/3x/4x, applied to ORIGINAL resolution
    # Ink Appearance (spec #6): "black" forces a clean near-black ink
    # color; "natural" preserves the signature's own original color
    # (blue ballpoint, gray pencil, ...) as estimated from the source
    # image; "custom" uses ink_color_bgr explicitly.
    ink_appearance: str = "black"   # "black" | "natural" | "custom"
    ink_color_bgr: tuple[int, int, int] | None = None


PRESETS: dict[str, PipelineParams] = {
    "Clean Scan": PipelineParams(
        sensitivity=140, strength=StrokeStrength.LIGHT, noise_removal=1,
        apply_perspective=False, crop=True, padding=24, ink_appearance="black",
    ),
    "Phone Photo": PipelineParams(
        sensitivity=165, strength=StrokeStrength.MEDIUM, noise_removal=2,
        apply_perspective=True, crop=True, padding=32, ink_appearance="black",
    ),
    "Faint Ink": PipelineParams(
        # Maximum stroke preservation, conservative noise removal (spec
        # "Faint Ink" goals): higher sensitivity to pull in weak pixels,
        # STRONG relative reinforcement to make the recovered strokes
        # visible, and noise_removal left low so small legitimate marks
        # (dots, thin flourish tails) aren't filtered as "noise".
        sensitivity=195, strength=StrokeStrength.STRONG, noise_removal=0,
        apply_perspective=True, crop=True, padding=32, ink_appearance="black",
    ),
    "Blue Pen": PipelineParams(
        # Color-aware segmentation, preserve the original ink color by
        # default rather than silently forcing black.
        sensitivity=165, strength=StrokeStrength.MEDIUM, noise_removal=2,
        apply_perspective=True, crop=True, padding=32, ink_appearance="natural",
    ),
    "Pencil / Gray": PipelineParams(
        # Recover low-contrast strokes; avoid deleting thin detail --
        # higher sensitivity than Phone Photo, light noise removal, and
        # natural ink appearance since pencil is rarely meant to look
        # like solid black ballpoint.
        sensitivity=185, strength=StrokeStrength.MEDIUM, noise_removal=1,
        apply_perspective=True, crop=True, padding=32, ink_appearance="natural",
    ),
    "Bold Signature": PipelineParams(
        # Already-dark handwriting: clean background, subtle
        # reinforcement, avoid over-thickening.
        sensitivity=120, strength=StrokeStrength.LIGHT, noise_removal=2,
        apply_perspective=False, crop=True, padding=20, ink_appearance="black",
    ),
    "Maximum Clean": PipelineParams(
        # Messy paper / strong shadows / noisy photographs: aggressive
        # background cleanup, but handwriting protection (the evidence
        # map + reconstruction-by-dilation) still applies underneath.
        sensitivity=150, strength=StrokeStrength.STRONG, noise_removal=4,
        apply_perspective=True, crop=True, padding=28, ink_appearance="black",
    ),
    "Document Signature": PipelineParams(
        # For PDFs/contracts/forms: pure black, transparent background,
        # clean edges, tight professional crop.
        sensitivity=150, strength=StrokeStrength.MEDIUM, noise_removal=2,
        apply_perspective=True, crop=True, padding=14, transparent=True,
        ink_appearance="black",
    ),
    "Natural": PipelineParams(
        # Stay visually close to the original: minimal alteration,
        # preserve ink appearance, subtle cleanup only.
        sensitivity=155, strength=StrokeStrength.ORIGINAL, noise_removal=1,
        apply_perspective=False, crop=True, padding=32, ink_appearance="natural",
    ),
}

DEFAULT_PRESET = "Phone Photo"

# Preset -> one-line UI subtitle (spec #22: communicate purpose, not
# parameters). Kept in one place so the UI never hardcodes copy that can
# drift from the actual preset list.
PRESET_SUBTITLES: dict[str, str] = {
    "Clean Scan": "Flatbed/document scanner, clean white paper",
    "Phone Photo": "Camera photo, shadows or uneven lighting",
    "Faint Ink": "Light pen pressure, faded signatures",
    "Blue Pen": "Blue ballpoint ink",
    "Pencil / Gray": "Pencil or light gray ink",
    "Bold Signature": "Already dark, high-contrast ink",
    "Maximum Clean": "Messy/textured paper, heavy cleanup",
    "Document Signature": "Transparent, tight crop, for PDFs/contracts",
    "Natural": "Minimal changes, closest to the original",
}


def recommend_preset(original_bgr) -> tuple[str, str]:
    """
    Smart Preset Selection (spec #20): analyze the image and recommend a
    preset with a short human-readable reason. This is advisory only --
    it never overrides process_image()'s own confidence checks, and the
    user can always pick a different preset.

    V6.1: this is now a thin wrapper around the single shared
    `analysis.analyze_image()` -- see that module's docstring for why
    (this used to have its own independent classifier that could
    disagree with pipeline.auto_params()'s separate one).
    """
    from . import analysis
    result = analysis.analyze_image(original_bgr)
    return result.recommended_preset, result.reason
