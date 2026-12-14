"""
Controlled, stroke-width-adaptive reinforcement.

V4 thickened strokes with a single global dilation whose kernel size was
directly tied to a 0-8 slider -- at the high end (8 -> 17x17 ellipse) this
reliably closes loops and merges adjacent letters, "redrawing" the
signature rather than reinforcing it (explicitly disallowed by the spec).

The first rewrite (V5) fixed the worst of this with a small fixed-radius
cap (max 3px at working resolution) per named strength level. That is
safe, but not truly adaptive (spec #11): +2px reads very differently on
a thick marker signature than on a fine ballpoint one.

This version (V5.1) instead reinforces by a *relative percentage* of the
signature's own estimated median stroke width (Light=+15%, Medium=+30%,
Strong=+50%, Maximum=+70%), so the same named strength feels
proportionally similar regardless of the input pen. An absolute pixel
ceiling is still enforced underneath the relative computation as a hard
safety backstop against pathological stroke-width estimates.
"""

from __future__ import annotations

import cv2
import numpy as np
from enum import IntEnum

from .stroke_width import estimate_stroke_width


class StrokeStrength(IntEnum):
    ORIGINAL = 0
    LIGHT = 1
    MEDIUM = 2
    STRONG = 3
    MAXIMUM = 4


# Relative stroke-width growth per strength level (spec #11), as a
# fraction added to the estimated median stroke width. Converted to a
# per-side dilation radius as (median_width * pct) / 2.
_PERCENT_BY_STRENGTH = {
    StrokeStrength.ORIGINAL: 0.0,
    StrokeStrength.LIGHT: 0.15,
    StrokeStrength.MEDIUM: 0.30,
    StrokeStrength.STRONG: 0.50,
    StrokeStrength.MAXIMUM: 0.70,
}

# Absolute safety ceiling (px, working resolution) regardless of what the
# relative computation suggests -- keeps a pathological stroke-width
# estimate (e.g. one giant blob from a bad segmentation) from producing a
# kernel large enough to merge letters or close loops.
_MAX_RADIUS_PX = 4


def reinforce_strokes(
    mask: np.ndarray,
    strength: StrokeStrength,
    stroke_width_median: float | None = None,
) -> np.ndarray:
    """
    Apply bounded, stroke-width-adaptive dilation to reinforce (not
    redraw) strokes. `stroke_width_median` can be passed in by the
    caller (e.g. from an already-computed analysis) to avoid
    recomputing the distance transform; otherwise it's estimated here.
    """
    pct = _PERCENT_BY_STRENGTH.get(StrokeStrength(strength), 0.0)
    out = mask
    if pct > 0 and np.any(mask):
        if stroke_width_median is None:
            stroke_width_median = estimate_stroke_width(mask).median_width
        # Fall back to a small fixed width if estimation degenerates
        # (e.g. a single-pixel-wide mask with no measurable ridge).
        base_width = stroke_width_median if stroke_width_median > 0.5 else 2.0
        radius = int(round((base_width * pct) / 2.0))
        radius = max(0, min(radius, _MAX_RADIUS_PX))
        if radius > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            out = cv2.dilate(out, kernel)
    # Close only single-pixel gaps (3x3) -- this fills tiny broken-stroke
    # artifacts from thresholding without acting as additional thickening.
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return out
