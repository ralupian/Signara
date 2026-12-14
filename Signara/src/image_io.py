"""
Image loading, EXIF-safe orientation, format normalization, and safe
resolution capping for very large photos/scans.

Design notes (see README "Technical improvements" for rationale):
- V4 used cv2.imread directly, which ignores EXIF orientation. Photos taken
  on phones held sideways would silently load rotated.
- V4 had no large-image safeguard, so a 40MP photo could blow up memory
  during Gaussian blur / adaptive threshold (each intermediate is a full
  copy). We cap a *working* resolution for detection/mask stages and only
  return to full resolution for the final output.
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from PIL import Image, ImageOps

# Longest-side cap (px) for the *working* copy used during mask estimation.
# The user's requested output scale is applied to the ORIGINAL resolution,
# not this working copy, so quality is not capped by this constant.
MAX_WORKING_DIMENSION = 2600

# Hard safety ceiling on the original image's longest side. Above this we
# refuse to load rather than risk an out-of-memory crash on a low-RAM PC.
MAX_INPUT_DIMENSION = 12000

# Hard safety ceiling on TOTAL pixel count (V6.2 fix): the dimension cap
# above only bounds the longest side -- a 12000x12000 image (144 million
# pixels) passes it while still being large enough that the pipeline's
# several full-resolution intermediate arrays (original, EXIF-corrected
# copy, alpha at output_scale, etc.) can add up to hundreds of MB to
# multiple GB. This is a genuinely different constraint (area, not
# length) and needs its own check.
MAX_INPUT_PIXELS = 50_000_000  # ~50MP, e.g. 8660x5774

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


class ImageLoadError(ValueError):
    """Raised for any input image that cannot be safely read."""


def load_image_bgr(path: str | Path) -> np.ndarray:
    """
    Load an image as a 3-channel BGR uint8 array (OpenCV convention),
    with EXIF orientation applied and alpha flattened onto white.

    Uses Pillow for reading because Pillow correctly honors EXIF
    orientation tags and handles WEBP/TIFF variants more robustly than
    OpenCV's imread, which silently ignores EXIF and can return None for
    formats it doesn't recognize instead of raising.
    """
    path = Path(path)
    if not path.exists():
        raise ImageLoadError(f"File not found: {path.name}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ImageLoadError(f"Unsupported file type: {path.suffix}")

    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)  # correct EXIF rotation
            if im is None:
                raise ImageLoadError(f"Could not decode image: {path.name}")

            if max(im.size) > MAX_INPUT_DIMENSION:
                raise ImageLoadError(
                    f"Image is too large ({im.size[0]}x{im.size[1]}). "
                    f"Maximum supported dimension is {MAX_INPUT_DIMENSION}px."
                )
            if im.size[0] * im.size[1] > MAX_INPUT_PIXELS:
                raise ImageLoadError(
                    f"Image has too many pixels ({im.size[0]}x{im.size[1]} = "
                    f"{im.size[0] * im.size[1]:,} px). Maximum supported is "
                    f"{MAX_INPUT_PIXELS:,} px total -- try downscaling the photo first."
                )

            if im.mode in ("RGBA", "LA"):
                # Flatten transparency onto white so downstream ink-vs-paper
                # logic always sees a plausible "paper" background instead
                # of undefined/black pixels.
                background = Image.new("RGB", im.size, (255, 255, 255))
                rgba = im.convert("RGBA")
                background.paste(rgba, mask=rgba.split()[3])
                im = background
            else:
                im = im.convert("RGB")

            rgb = np.array(im)
    except ImageLoadError:
        raise
    except Exception as exc:  # Pillow raises many distinct exception types
        raise ImageLoadError(f"Could not read '{path.name}': {exc}") from exc

    bgr = rgb[:, :, ::-1].copy()
    return bgr


def read_dpi(path: str | Path) -> tuple[float, float] | None:
    """
    Read the source image's DPI, if any (spec #42: "preserve DPI where
    practical"). Returns None if the file has no DPI info -- most phone
    photos and screenshots don't, which is normal, not an error.

    Metadata note (spec #42 "Privacy Export -- remove image metadata"):
    this is the ONLY piece of source metadata this application ever
    reads or forwards to the exported file. EXIF fields such as camera
    model, GPS location, and capture timestamp are never read for any
    purpose beyond the orientation correction above (which is applied,
    not carried into the output), and save_image() below never embeds
    any EXIF block -- so exported files carry no camera/location/time
    metadata regardless of any setting.
    """
    path = Path(path)
    try:
        with Image.open(path) as im:
            dpi = im.info.get("dpi")
            if dpi and dpi[0] > 0 and dpi[1] > 0:
                return (float(dpi[0]), float(dpi[1]))
    except Exception:  # noqa: BLE001 -- DPI is a nice-to-have, never block loading on it
        pass
    return None


def save_image(path: str | Path, img: np.ndarray, dpi: tuple[float, float] | None = None) -> None:
    """
    Save a BGR (3-channel) or BGRA (4-channel) uint8 array.

    JPG cannot store alpha; if a 4-channel image is written to a .jpg/.jpeg
    path, the alpha channel is flattened onto white first rather than
    silently corrupting the file or letting cv2 drop the channel in an
    undefined way.

    `dpi`, if given, is written into the output file's DPI metadata
    (print-size accuracy) via Pillow -- this is the only metadata this
    function ever writes. No EXIF, no GPS, no camera info, no
    timestamps: cv2.imwrite (used when dpi is None) never embeds any of
    that, and the Pillow save path here writes only the dpi field.
    """
    import cv2

    path = Path(path)
    if img is None:
        raise ImageLoadError("Nothing to save.")

    is_jpeg = path.suffix.lower() in (".jpg", ".jpeg")
    if is_jpeg and img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32)
        white = np.full_like(rgb, 255.0)
        flattened = (rgb * alpha + white * (1 - alpha)).astype(np.uint8)
        img = flattened

    path.parent.mkdir(parents=True, exist_ok=True)

    if dpi is not None:
        # Route through Pillow (cv2.imwrite has no DPI-writing option).
        if img.ndim == 3 and img.shape[2] == 4:
            rgba = img[:, :, [2, 1, 0, 3]]
            im = Image.fromarray(rgba, mode="RGBA")
        else:
            rgb = img[:, :, ::-1]
            im = Image.fromarray(rgb, mode="RGB")
        save_kwargs = {"dpi": dpi}
        if is_jpeg:
            save_kwargs["quality"] = 95
        im.save(path, **save_kwargs)
        return

    ok = cv2.imwrite(str(path), img)
    if not ok:
        raise ImageLoadError(f"Failed to write file: {path.name}")


def make_working_copy(img_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Return (working_image, scale_factor) where working_image's longest
    side is capped at MAX_WORKING_DIMENSION. scale_factor is
    working_size / original_size, so original coordinates can be
    recovered by dividing by scale_factor.

    If the image is already small, no resizing happens and scale is 1.0.
    """
    import cv2

    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= MAX_WORKING_DIMENSION:
        return img_bgr, 1.0

    scale = MAX_WORKING_DIMENSION / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    working = cv2.resize(img_bgr, new_size, interpolation=cv2.INTER_AREA)
    return working, scale
