"""
Centralized image analysis (V6.1).

Before this module existed, `pipeline.auto_params()` (used by the "Auto
Clean" button) and `presets.recommend_preset()` (used by the "Recommended:
X" banner shown on image load) each ran their OWN separate ad hoc
brightness/contrast/color classifier, with different thresholds (e.g.
`std < 30` in one, `std < 35` in the other). For a borderline image
these could genuinely disagree -- the banner recommending one preset
while Auto Clean silently applied different settings for what it
considered a different situation. That's confusing and undermines trust
in both features.

This module is now the single place that looks at an image and decides
what kind of photo it is. `auto_params()` and `recommend_preset()` both
call `analyze_image()` and adapt its one verdict to their own return
type, rather than each guessing independently.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import image_io


@dataclass
class ImageAnalysis:
    brightness: float          # mean grayscale value, 0-255
    contrast: float            # grayscale standard deviation
    blue_cast: float           # blue-channel mean minus red/green average
    recommended_preset: str    # a key in presets.PRESETS
    reason: str                # short human-readable explanation


def analyze_image(original_bgr: np.ndarray) -> ImageAnalysis:
    working, _ = image_io.make_working_copy(original_bgr)
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    std = float(np.std(gray))
    mean = float(np.mean(gray))

    b, g, r = (float(np.mean(working[:, :, i])) for i in range(3))
    blue_cast = b - ((r + g) / 2.0)

    if std < 30 and mean > 210:
        preset, reason = "Clean Scan", "Bright, low-noise, low-contrast image -- looks like a flatbed scan."
    elif blue_cast > 12:
        preset, reason = "Blue Pen", "A blue color cast was detected in the darker (ink) pixels."
    elif std > 55:
        preset, reason = "Phone Photo", "Uneven lighting/shadows detected -- looks like a camera photo."
    elif mean > 195 and std < 45:
        preset, reason = "Faint Ink", "Low contrast between ink and paper -- strokes may be faint."
    else:
        preset, reason = "Phone Photo", "No strong signal either way -- Phone Photo is the safest general default."

    return ImageAnalysis(
        brightness=mean, contrast=std, blue_cast=blue_cast,
        recommended_preset=preset, reason=reason,
    )
