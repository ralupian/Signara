"""
SVG vectorization (spec #31).

The spec explicitly warns against "crude tracing simply for the sake of
having SVG" and specifies the pipeline:

    clean mask -> contours -> curve simplification -> Bezier fitting -> SVG

This module follows that pipeline literally:

1. **contours**: `cv2.findContours` with `RETR_CCOMP` on the already-
   clean alpha mask (the same mask the raster export uses, after crop/
   composite) -- CCOMP gives a two-level hierarchy (outer boundary +
   holes), which is what a signature actually needs: letters like "o",
   "a", "e" have a genuine hole, and without hierarchy-aware fill those
   would render as solid blobs.
2. **curve simplification**: `cv2.approxPolyDP` reduces the (often
   thousands-of-points) raw contour to a much smaller polygon while
   respecting a max-deviation epsilon, so simplification never moves the
   traced edge further than `epsilon` pixels from the original mask.
3. **Bezier fitting**: the simplified polygon's vertices are treated as
   Catmull-Rom control points and converted to cubic Bezier segments
   (closed-loop, C1-continuous), which is what turns a polygonal outline
   into the smooth curves an SVG signature should have -- not just a
   "connect the simplified points with straight lines" trace.
4. **SVG**: a single `<path>` with `fill-rule="evenodd"` combining every
   subpath (each contour's Bezier path), so outer boundaries and holes
   render correctly as one shape.

LIMITATION (documented honestly, not glossed over): this is a solid
general-purpose raster-to-vector tracer, not a handwriting-specific
stroke-centerline vectorizer. It traces the *filled outline* of the
already-antialiased mask, which is appropriate for a signature that
will be filled/stamped (the common downstream use: a PDF signature
block), but it does not produce single-stroke-width centerline paths a
calligraphy/plotter tool might want. That would be a different (and
significantly larger) algorithm -- not implemented here.
"""

from __future__ import annotations

import cv2
import numpy as np


def _polygon_to_cubic_bezier_path(points: np.ndarray) -> str:
    """
    Convert a closed polygon (Nx2 float array) to an SVG path 'd' string
    using Catmull-Rom -> cubic Bezier conversion, so the traced outline
    is smooth rather than faceted straight-line segments.
    """
    n = len(points)
    if n < 3:
        return ""

    def p(i):
        return points[i % n]

    d = [f"M {points[0][0]:.2f},{points[0][1]:.2f}"]
    for i in range(n):
        p0, p1, p2, p3 = p(i - 1), p(i), p(i + 1), p(i + 2)
        # Standard Catmull-Rom -> Bezier control point formula.
        c1 = p1 + (p2 - p0) / 6.0
        c2 = p2 - (p3 - p1) / 6.0
        d.append(
            f"C {c1[0]:.2f},{c1[1]:.2f} {c2[0]:.2f},{c2[1]:.2f} {p2[0]:.2f},{p2[1]:.2f}"
        )
    d.append("Z")
    return " ".join(d)


def mask_to_svg_paths(mask: np.ndarray, simplify_epsilon: float = 1.6) -> list[str]:
    """
    Trace `mask` (uint8, ink=255) into a list of smoothed SVG subpath
    'd' strings (one per contour, both outer boundaries and holes --
    the caller combines them under a single evenodd-fill <path> so holes
    render correctly).
    """
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    paths = []
    for contour in contours:
        if len(contour) < 3:
            continue
        arc_len = cv2.arcLength(contour, True)
        if arc_len < 4:
            continue  # ignore speck-sized contours (sub-pixel noise, not a real shape)
        approx = cv2.approxPolyDP(contour, epsilon=simplify_epsilon, closed=True)
        pts = approx.reshape(-1, 2).astype(np.float64)
        if len(pts) < 3:
            continue
        path_d = _polygon_to_cubic_bezier_path(pts)
        if path_d:
            paths.append(path_d)
    return paths


def mask_to_svg(
    mask: np.ndarray,
    ink_color_bgr: tuple[int, int, int],
    canvas_size: tuple[int, int],
    simplify_epsilon: float = 1.6,
) -> str:
    """
    Build a complete standalone SVG document string for `mask` (uint8,
    ink=255) filled with `ink_color_bgr`, sized to `canvas_size` (w, h).
    """
    w, h = canvas_size
    paths = mask_to_svg_paths(mask, simplify_epsilon=simplify_epsilon)
    b, g, r = ink_color_bgr
    fill_hex = f"#{r:02x}{g:02x}{b:02x}"
    combined_d = " ".join(paths)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}">\n'
        f'  <path d="{combined_d}" fill="{fill_hex}" fill-rule="evenodd"/>\n'
        f"</svg>\n"
    )
