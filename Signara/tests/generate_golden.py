"""
Generate/refresh the golden-image regression fixture (spec #51).

This is a MANUAL script, not part of `python -m unittest discover` --
regenerating the golden fixture is a deliberate decision (the maintainer
reviewing an intentional algorithm change and accepting new numbers as
the new baseline), never something that should happen automatically as
a side effect of running the test suite.

Usage:
    python tests/generate_golden.py

See tests/synthetic.py for the important caveat that these are
synthetic OpenCV-drawn cases, not real scanned/photographed signatures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import pipeline, presets  # noqa: E402
from tests.synthetic import golden_cases  # noqa: E402

GOLDEN_PATH = Path(__file__).resolve().parent / "golden" / "golden_metrics.json"


def _metrics_for(image: np.ndarray) -> dict:
    params = presets.PipelineParams(apply_perspective=False)
    result = pipeline.process_image(image, params)
    non_white = np.any(result.image[:, :, :3] < 250, axis=2)
    ys, xs = np.where(non_white)
    if len(xs):
        bbox_fraction = float((xs.max() - xs.min()) * (ys.max() - ys.min())) / (
            result.image.shape[0] * result.image.shape[1]
        )
    else:
        bbox_fraction = 0.0
    return {
        "mask_confidence": round(result.mask_confidence, 4),
        "detection": round(result.quality.get("detection", 0.0), 4),
        "background_separation": round(result.quality.get("background_separation", 0.0), 4),
        "stroke_preservation": round(result.quality.get("stroke_preservation", 0.0), 4),
        "bbox_fraction": round(bbox_fraction, 4),
        "output_shape": list(result.image.shape[:2]),
    }


def main():
    fixture = {}
    for name, builder in golden_cases():
        image = builder()
        fixture[name] = _metrics_for(image)
        print(f"{name}: {fixture[name]}")

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text(json.dumps(fixture, indent=2, sort_keys=True) + "\n")
    print(f"\nWrote {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
