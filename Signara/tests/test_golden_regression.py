"""
Golden-image regression test (spec #51).

Checks that today's pipeline output for a fixed set of synthetic cases
(tests/synthetic.py) stays within tolerance of the recorded baseline in
tests/golden/golden_metrics.json. This is meant to catch "the algorithm
silently got worse" -- e.g. a change that quietly drops detection
confidence or shrinks the recovered signature bounding box -- without
requiring exact bit-for-bit output stability (which would make every
deliberate quality improvement a "failing" test).

If a change legitimately improves (or intentionally changes) results,
regenerate the fixture deliberately -- `python tests/generate_golden.py`
-- and review the diff before committing the new baseline. This test
must never regenerate the fixture itself.

LIMITATION: see tests/synthetic.py's module docstring -- these are
synthetic cases, not real scanned/photographed signatures.
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import pipeline, presets  # noqa: E402
from tests.synthetic import golden_cases  # noqa: E402

GOLDEN_PATH = Path(__file__).resolve().parent / "golden" / "golden_metrics.json"

# Generous tolerances: this test is a "did something drift a lot"
# tripwire, not a bit-exactness check. Small, expected fluctuation from
# legitimate tuning should not fail CI; a large unexplained drop should.
TOLERANCES = {
    "mask_confidence": 0.15,
    "detection": 0.15,
    "background_separation": 0.15,
    "stroke_preservation": 0.20,
    "bbox_fraction": 0.12,
}


def _metrics_for(image):
    import numpy as np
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
        "mask_confidence": result.mask_confidence,
        "detection": result.quality.get("detection", 0.0),
        "background_separation": result.quality.get("background_separation", 0.0),
        "stroke_preservation": result.quality.get("stroke_preservation", 0.0),
        "bbox_fraction": bbox_fraction,
    }


@unittest.skipUnless(GOLDEN_PATH.exists(), "No golden fixture yet -- run tests/generate_golden.py first")
class TestGoldenRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads(GOLDEN_PATH.read_text())
        cls.cases = dict(golden_cases())

    def test_each_golden_case_within_tolerance(self):
        for name, baseline in self.golden.items():
            with self.subTest(case=name):
                self.assertIn(name, self.cases, f"golden fixture references unknown case '{name}'")
                current = _metrics_for(self.cases[name]())
                for metric, tolerance in TOLERANCES.items():
                    if metric not in baseline:
                        continue
                    delta = abs(current[metric] - baseline[metric])
                    self.assertLessEqual(
                        delta, tolerance,
                        f"{name}.{metric} drifted {delta:.3f} (baseline {baseline[metric]:.3f}, "
                        f"now {current[metric]:.3f}) -- exceeds tolerance {tolerance}. "
                        f"If this is an intentional quality change, review it and regenerate "
                        f"the fixture with tests/generate_golden.py.",
                    )


if __name__ == "__main__":
    unittest.main()
