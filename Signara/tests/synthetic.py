"""
Synthetic signature/paper generators shared by the unit tests and the
golden-image regression scaffold (spec #51).

IMPORTANT LIMITATION (documented here and in CHANGELOG.md): these are
OpenCV-drawn synthetic images, not real scans/photos of real handwriting.
They're useful for catching gross regressions (a code change that
suddenly erases most strokes, or starts hallucinating a blob where there
was paper) but they are NOT a substitute for a real photographed/scanned
test corpus. Real ink has irregular pressure, real paper has real
texture/lighting, and a real camera has real noise/blur characteristics
that cv2.putText + Gaussian noise do not reproduce. Before trusting this
as a genuine production regression safety net, replace/extend this set
with real sample images and regenerate the golden fixture.
"""

from __future__ import annotations

import cv2
import numpy as np


def make_textured_paper(h, w, mean=232, noise_std=6, seed=0):
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), mean, np.uint8).astype(np.int16)
    noise = rng.normal(0, noise_std, (h, w, 1)).astype(np.int16)
    base = np.clip(base + noise, 0, 255).astype(np.uint8)
    return base


def make_shadowed_paper(h, w, mean=225, noise_std=8, seed=1):
    """Paper with a diagonal illumination gradient, approximating a
    phone-photo shadow rather than a flat scanner background."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    gradient = ((xx + yy) / (h + w)) * 60  # 0..~60 brightness falloff
    base = np.full((h, w, 3), mean, np.float32) - gradient[:, :, None]
    noise = rng.normal(0, noise_std, (h, w, 1))
    base = np.clip(base + noise, 0, 255).astype(np.uint8)
    return base


def draw_signature(canvas, color, thickness=1, seed=0):
    text_color = tuple(int(c) for c in color)
    cv2.putText(canvas, "Signature", (60, canvas.shape[0] // 2), cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
                2.2, text_color, thickness, cv2.LINE_AA)
    return canvas


# Named golden cases: (name, builder) -- each builder takes no args and
# returns a ready-to-process BGR image. Kept as a list (not a dict) so
# insertion order is stable across Python versions for reproducible runs.
def golden_cases():
    def clean_black():
        c = make_textured_paper(400, 900, noise_std=3)
        return draw_signature(c, (10, 10, 10), thickness=2)

    def faint_black():
        c = make_textured_paper(400, 900, mean=225, noise_std=6)
        return draw_signature(c, (150, 150, 150), thickness=1)

    def blue_pen():
        c = make_textured_paper(400, 900, noise_std=3)
        return draw_signature(c, (200, 40, 20), thickness=2)  # BGR: strong blue

    def gray_pencil():
        c = make_textured_paper(400, 900, noise_std=4)
        return draw_signature(c, (140, 140, 140), thickness=2)

    def shadowed_phone_photo():
        c = make_shadowed_paper(500, 1000, noise_std=8)
        return draw_signature(c, (20, 20, 20), thickness=3)

    def thick_bold():
        c = make_textured_paper(400, 900, noise_std=3)
        return draw_signature(c, (5, 5, 5), thickness=6)

    return [
        ("clean_black", clean_black),
        ("faint_black", faint_black),
        ("blue_pen", blue_pen),
        ("gray_pencil", gray_pencil),
        ("shadowed_phone_photo", shadowed_phone_photo),
        ("thick_bold", thick_bold),
    ]
