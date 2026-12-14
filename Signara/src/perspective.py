"""
Confidence-gated perspective correction.

V4's correct_perspective() applied a perspective warp to *any* large
4-sided contour it found, with no confidence check. On busy backgrounds,
desks, or shadows, this can easily misidentify a quadrilateral and warp a
perfectly good signature into a distorted mess -- exactly the failure mode
called out in the spec ("False perspective detection can destroy a
perfectly good signature").

This version scores each candidate quadrilateral and only warps when the
score clears a high bar. Otherwise it returns the original image
untouched, along with a confidence value the UI can surface.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass

CONFIDENCE_THRESHOLD = 0.78


@dataclass
class PerspectiveResult:
    image: np.ndarray
    applied: bool
    confidence: float


@dataclass
class QuadDetection:
    quad: np.ndarray | None   # (4,2) float32 corners in tl,tr,br,bl order, or None
    confidence: float


def _quad_score(approx: np.ndarray, contour_area: float, img_area: float, gray: np.ndarray) -> float:
    """
    Score a 4-point candidate from 0..1 on how convincingly it looks like
    a photographed rectangular document, using several independent
    signals rather than area alone.

    V6.1: the original four signals (coverage/convexity/angle/aspect)
    only answer "does this look like a rectangle" -- a picture frame, a
    book cover, a rectangular table edge, or a phone screen all score
    well on every one of them. A 5th signal, `interior_plausibility`,
    was added specifically to answer the actually-relevant question:
    "does the INSIDE of this rectangle look like a paper document"
    (bright-ish, with some but not extreme variance -- not a flat single
    color, and not a busy photographic scene). It's weighted the most
    heavily of the five for exactly that reason.
    """
    pts = approx.reshape(4, 2).astype(np.float32)

    # 1. Coverage: a real document photo usually fills a large, but not
    #    total, fraction of the frame.
    coverage = contour_area / img_area
    coverage_score = np.clip((coverage - 0.35) / (0.9 - 0.35), 0.0, 1.0)

    # 2. Convexity: real paper edges are convex; noisy contours from
    #    texture/shadows usually are not.
    convex_score = 1.0 if cv2.isContourConvex(approx) else 0.0

    # 3. Angle regularity: corners should be close to 90 degrees.
    def angle(p0, p1, p2):
        v1, v2 = p0 - p1, p2 - p1
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        return np.degrees(np.arccos(np.clip(cosang, -1, 1)))

    angles = [angle(pts[i - 1], pts[i], pts[(i + 1) % 4]) for i in range(4)]
    angle_dev = np.mean([abs(a - 90) for a in angles])
    angle_score = np.clip(1.0 - angle_dev / 35.0, 0.0, 1.0)

    # 4. Aspect sanity: reject absurdly thin slivers.
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).ravel()
    tl, tr, br, bl = pts[np.argmin(sums)], pts[np.argmin(diffs)], pts[np.argmax(sums)], pts[np.argmax(diffs)]
    width = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    height = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    aspect = max(width, height) / max(1.0, min(width, height))
    aspect_score = 1.0 if aspect <= 4.0 else np.clip(1.0 - (aspect - 4.0) / 4.0, 0.0, 1.0)

    # 5. Interior plausibility: does the INSIDE of the quad look like
    #    paper (bright-ish, moderate variance), rather than a uniformly
    #    flat colored surface (a book cover, a phone screen, a plain
    #    rectangular border on a background) or a busy photographic
    #    scene (a window, a picture)?
    interior_score = _interior_plausibility(gray, approx)

    return float(
        0.22 * coverage_score + 0.14 * convex_score + 0.14 * angle_score
        + 0.10 * aspect_score + 0.40 * interior_score
    )


def _interior_plausibility(gray: np.ndarray, approx: np.ndarray) -> float:
    """
    Sample the interior of a candidate quad (eroded inward so the sample
    doesn't include the border/edge itself) and score how paper-like its
    brightness/variance profile is, AND whether there's actually some
    edge/content density inside it.

    The content-density term (V6.1) is what actually distinguishes "a
    photographed document" from "a rectangle" -- a plain rectangular
    border or a picture-frame edge can have paper-plausible brightness
    and even paper-plausible noise variance while having essentially no
    edges inside it; a real photographed page (even without a signature
    yet, and certainly with one) has measurably more.
    """
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, approx.reshape(-1, 1, 2).astype(np.int32), 255)
    mask = cv2.erode(mask, np.ones((15, 15), np.uint8))
    if not np.any(mask):
        return 0.0

    interior = gray[mask > 0]
    mean_b = float(interior.mean())
    std_b = float(interior.std())

    brightness_score = float(np.clip((mean_b - 90.0) / (200.0 - 90.0), 0.0, 1.0))

    if 4.0 <= std_b <= 65.0:
        variance_score = 1.0
    else:
        variance_score = float(np.clip(1.0 - abs(std_b - 34.5) / 60.0, 0.0, 0.6))

    roi = cv2.bitwise_and(gray, gray, mask=mask)
    edges = cv2.bitwise_and(cv2.Canny(roi, 40, 120), mask)
    edge_density = float(np.count_nonzero(edges)) / max(1, np.count_nonzero(mask))
    # Calibrated against synthetic paper-with-signature (~0.011-0.012),
    # blank-but-textured paper (~0.006), and a flat rectangle interior
    # (~0.004) -- see CHANGELOG for the measurements this range is from.
    content_score = float(np.clip((edge_density - 0.003) / (0.010 - 0.003), 0.0, 1.0))

    return float(0.35 * brightness_score + 0.25 * variance_score + 0.40 * content_score)


def detect_document_quad(src: np.ndarray) -> QuadDetection:
    """
    Detect the best candidate document quadrilateral without warping
    anything. Coordinates are in `src`'s own pixel space, so callers that
    ran detection on a downscaled working copy must rescale the returned
    quad before warping a different-resolution image.
    """
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 130)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    h, w = gray.shape
    img_area = float(h * w)

    best_score = 0.0
    best_quad = None

    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:40]:
        area = cv2.contourArea(contour)
        if area <= 0.30 * img_area:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) != 4:
            continue

        # Reject candidates whose bounding box is (near-)identical to the
        # full frame. On busy/noisy photos, Canny + dilate can fuse edge
        # activity along the image border itself into one blob whose
        # contour is essentially the photo's own rectangle -- this is an
        # artifact of the frame, not a detected document, but it scores
        # perfectly on coverage/angle/convexity/aspect. A real
        # photographed document practically never has all four corners
        # sitting within a few pixels of the raw image boundary.
        bx, by, bw, bh = cv2.boundingRect(approx)
        touches_all_edges = (
            bx <= 3 and by <= 3
            and bx + bw >= w - 3 and by + bh >= h - 3
        )
        if touches_all_edges:
            continue

        score = _quad_score(approx, area, img_area, gray)
        if score > best_score:
            best_score = score
            best_quad = approx

    if best_quad is None or best_score < CONFIDENCE_THRESHOLD:
        return QuadDetection(quad=None, confidence=best_score)

    pts = best_quad.reshape(4, 2).astype(np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).ravel()
    tl, tr, br, bl = pts[np.argmin(sums)], pts[np.argmin(diffs)], pts[np.argmax(sums)], pts[np.argmax(diffs)]
    width = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    height = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    if width < 300 or height < 300:
        return QuadDetection(quad=None, confidence=best_score)

    return QuadDetection(quad=np.array([tl, tr, br, bl], np.float32), confidence=best_score)


def warp_to_quad(src: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Warp `src` so that `quad` (tl,tr,br,bl, in src's coordinate space) becomes a rectangle."""
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(src, matrix, (width, height), borderValue=(255, 255, 255))


def correct_perspective(src: np.ndarray) -> PerspectiveResult:
    """
    Convenience single-image wrapper (detect + warp on the same image).
    Only warps when confidence >= CONFIDENCE_THRESHOLD; otherwise returns
    the source image unchanged with the best confidence found (possibly 0).
    """
    detection = detect_document_quad(src)
    if detection.quad is None:
        return PerspectiveResult(image=src, applied=False, confidence=detection.confidence)
    warped = warp_to_quad(src, detection.quad)
    return PerspectiveResult(image=warped, applied=True, confidence=detection.confidence)
