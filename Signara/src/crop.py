"""
Signature-aware cropping.

V4 cropped to the bounding box of every surviving mask pixel with a fixed
32px pad. That's mostly fine *once the mask is right*, but it has no
concept of "this dot/accent is far outside the main cluster and is
probably a stray noise speck, not part of the signature" vs. "this dot is
a legitimate disconnected part (an i-dot, a flourish) that must not be
excluded." We keep the same "include everything in the mask" behavior
(never silently drop signature content at crop time -- that's a job for
noise removal, not cropping) but make padding configurable and guard
against a degenerate all-empty mask.
"""

from __future__ import annotations

import numpy as np


def crop_to_content(mask: np.ndarray, image: np.ndarray, padding: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """
    Crop both `mask` and `image` (same H,W) to the bounding box of all
    non-zero mask pixels, plus `padding` on each side (clamped to image
    bounds). Returns (cropped_mask, cropped_image) unchanged if the mask
    is empty.
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return mask, image
    h, w = mask.shape[:2]
    y0 = max(0, int(ys.min()) - padding)
    y1 = min(h, int(ys.max()) + padding + 1)
    x0 = max(0, int(xs.min()) - padding)
    x1 = min(w, int(xs.max()) + padding + 1)
    return mask[y0:y1, x0:x1], image[y0:y1, x0:x1]
