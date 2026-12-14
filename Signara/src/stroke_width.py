"""
Adaptive stroke-width estimation.

Spec #11: reinforcement should scale to the signature's own actual pen
width -- a relative percentage of "how thick is this person's stroke",
not a fixed pixel count. +2px reads as "slightly bolder" on a thick
marker signature and as "redrawn/merged" on a fine ballpoint one.

This uses a distance transform rather than a full skeletonization
(which would add a dependency / a slower algorithm) as a cheap, robust
approximation: for a filled stroke blob, the distance-transform value at
the stroke's centerline is ~half the local stroke width. We approximate
"centerline" as local maxima of the distance transform within the mask.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class StrokeWidthEstimate:
    min_width: float
    median_width: float
    max_width: float


def _ridge_values(dist: np.ndarray, mask: np.ndarray) -> np.ndarray:
    dilated = cv2.dilate(dist, np.ones((3, 3), np.float32))
    ridge = (dist >= dilated - 1e-3) & (mask > 0) & (dist > 0.5)
    return dist[ridge]


def estimate_stroke_width(mask: np.ndarray) -> StrokeWidthEstimate:
    """
    Estimate the signature's minimum/median/maximum stroke width in
    working-resolution pixels. Returns all-zero on an empty mask.
    """
    if mask is None or not np.any(mask):
        return StrokeWidthEstimate(0.0, 0.0, 0.0)

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    ridge_vals = _ridge_values(dist, mask)
    if ridge_vals.size == 0:
        return StrokeWidthEstimate(0.0, 0.0, 0.0)

    widths = ridge_vals * 2.0
    return StrokeWidthEstimate(
        min_width=float(np.percentile(widths, 5)),
        median_width=float(np.median(widths)),
        max_width=float(np.percentile(widths, 95)),
    )
