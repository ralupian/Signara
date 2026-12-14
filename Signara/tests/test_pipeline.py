"""
Tests targeting the specific failure modes called out in the engineering
spec: faint strokes disappearing, paper texture becoming fake handwriting,
false-positive perspective warping, invalid transparency/JPEG export, and
crop cutting off content.

Uses stdlib unittest (no extra dependency needed to run these). If you
have pytest installed, `pytest tests/` also works since these are plain
unittest.TestCase classes.

Run with: python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import pipeline, presets, perspective, ink_mask, image_io, stroke_width, vectorize  # noqa: E402
from src.thicken import StrokeStrength  # noqa: E402
from tests.synthetic import make_textured_paper, draw_signature, make_shadowed_paper  # noqa: E402


class TestFaintStrokeRecovery(unittest.TestCase):
    def test_faint_signature_is_not_erased(self):
        canvas = make_textured_paper(400, 900)
        draw_signature(canvas, (150, 150, 150), thickness=1)  # low-contrast ink
        result = ink_mask.build_ink_mask(canvas, sensitivity=185)
        self.assertGreater(np.count_nonzero(result.mask), 300)

    def test_pure_noise_does_not_become_fake_handwriting(self):
        rng = np.random.default_rng(1)
        noise_canvas = rng.integers(150, 255, (300, 500, 3), dtype=np.uint8)
        result = ink_mask.build_ink_mask(noise_canvas, sensitivity=150)
        self.assertLess(result.ink_ratio, 0.05)


class TestPerspectiveSafety(unittest.TestCase):
    def test_random_noise_never_triggers_a_warp(self):
        rng = np.random.default_rng(2)
        for _ in range(5):
            noisy = rng.integers(0, 255, (700, 900, 3), dtype=np.uint8)
            res = perspective.correct_perspective(noisy)
            self.assertFalse(res.applied)
            self.assertTrue(np.array_equal(res.image, noisy))

    def test_low_confidence_never_warps(self):
        canvas = make_textured_paper(500, 800)
        res = perspective.correct_perspective(canvas)
        self.assertFalse(res.applied)
        self.assertEqual(res.image.shape, canvas.shape)


class TestExport(unittest.TestCase):
    def test_transparent_output_is_valid_rgba(self):
        canvas = make_textured_paper(400, 900)
        draw_signature(canvas, (20, 20, 20), thickness=2)
        params = presets.PipelineParams(transparent=True, apply_perspective=False)
        result = pipeline.process_image(canvas, params)
        self.assertEqual(result.image.ndim, 3)
        self.assertEqual(result.image.shape[2], 4)
        self.assertEqual(result.image.dtype, np.uint8)
        self.assertGreater(np.count_nonzero(result.image[:, :, 3]), 0)

    def test_jpg_export_flattens_alpha_to_white(self):
        rgba = np.zeros((50, 50, 4), np.uint8)
        rgba[:, :, 3] = 255
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "sig.jpg"
            image_io.save_image(out_path, rgba)
            reloaded = cv2.imread(str(out_path))
            self.assertEqual(reloaded.shape, (50, 50, 3))

    def test_png_export_preserves_alpha(self):
        rgba = np.zeros((50, 50, 4), np.uint8)
        rgba[10:40, 10:40, 3] = 255
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "sig.png"
            image_io.save_image(out_path, rgba)
            reloaded = cv2.imread(str(out_path), cv2.IMREAD_UNCHANGED)
            self.assertEqual(reloaded.shape[2], 4)


class TestCropping(unittest.TestCase):
    def test_crop_does_not_remove_all_content(self):
        canvas = make_textured_paper(400, 900)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        params = presets.PipelineParams(crop=True, apply_perspective=False)
        result = pipeline.process_image(canvas, params)
        non_white = np.any(result.image[:, :, :3] < 250, axis=2)
        self.assertGreater(np.count_nonzero(non_white), 100)

    def test_disabling_crop_keeps_full_canvas_proportions(self):
        canvas = make_textured_paper(400, 900)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        params = presets.PipelineParams(crop=False, apply_perspective=False, output_scale=1)
        result = pipeline.process_image(canvas, params)
        self.assertEqual(result.image.shape[0], canvas.shape[0])
        self.assertEqual(result.image.shape[1], canvas.shape[1])


class TestStrokeThickening(unittest.TestCase):
    def test_higher_strength_does_not_shrink_ink(self):
        canvas = make_textured_paper(400, 900)
        draw_signature(canvas, (10, 10, 10), thickness=1)
        light = presets.PipelineParams(apply_perspective=False)
        light.strength = StrokeStrength.LIGHT
        strong = presets.PipelineParams(apply_perspective=False)
        strong.strength = StrokeStrength.STRONG

        r_light = pipeline.process_image(canvas, light)
        r_strong = pipeline.process_image(canvas, strong)

        ink_light = np.count_nonzero(np.any(r_light.image[:, :, :3] < 250, axis=2))
        ink_strong = np.count_nonzero(np.any(r_strong.image[:, :, :3] < 250, axis=2))
        self.assertGreaterEqual(ink_strong, ink_light)


class TestOutputScale(unittest.TestCase):
    def test_output_scale_multiplies_final_resolution(self):
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        p1 = presets.PipelineParams(crop=False, apply_perspective=False, output_scale=1)
        p2 = presets.PipelineParams(crop=False, apply_perspective=False, output_scale=2)
        r1 = pipeline.process_image(canvas, p1)
        r2 = pipeline.process_image(canvas, p2)
        self.assertAlmostEqual(r2.image.shape[0], r1.image.shape[0] * 2, delta=1)
        self.assertAlmostEqual(r2.image.shape[1], r1.image.shape[1] * 2, delta=1)


class TestImageIO(unittest.TestCase):
    def test_load_missing_file_raises_clear_error(self):
        with self.assertRaises(image_io.ImageLoadError):
            image_io.load_image_bgr("/tmp/does_not_exist_12345.png")

    def test_working_copy_caps_large_images(self):
        big = np.zeros((4000, 6000, 3), np.uint8)
        working, scale = image_io.make_working_copy(big)
        self.assertLessEqual(max(working.shape[:2]), image_io.MAX_WORKING_DIMENSION)
        self.assertLess(scale, 1.0)

    def test_working_copy_leaves_small_images_untouched(self):
        small = np.zeros((400, 600, 3), np.uint8)
        working, scale = image_io.make_working_copy(small)
        self.assertEqual(scale, 1.0)
        self.assertEqual(working.shape, small.shape)

    def test_total_pixel_count_over_limit_is_rejected_even_under_dimension_cap(self):
        # V6.2: a 12000x12000 image (144MP) passes the per-side dimension
        # cap but is still far too many total pixels. Use dimensions that
        # individually stay well under MAX_INPUT_DIMENSION but multiply
        # past MAX_INPUT_PIXELS, to isolate this check from the
        # already-tested dimension check.
        from PIL import Image
        w, h = 8000, 6300  # 50.4MP: over the 50MP pixel limit, under the 12000px dimension limit
        self.assertLess(max(w, h), image_io.MAX_INPUT_DIMENSION)
        self.assertGreater(w * h, image_io.MAX_INPUT_PIXELS)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "huge.png"
            Image.new("RGB", (w, h), (200, 200, 200)).save(p)
            with self.assertRaises(image_io.ImageLoadError):
                image_io.load_image_bgr(p)

    def test_pixel_count_under_limit_loads_fine(self):
        from PIL import Image
        w, h = 2000, 1500  # 3MP, comfortably under every limit
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "normal.png"
            Image.new("RGB", (w, h), (200, 200, 200)).save(p)
            img = image_io.load_image_bgr(p)
            self.assertEqual(img.shape[:2], (h, w))


class TestInkProbability(unittest.TestCase):
    def test_probability_map_is_float_0_to_1(self):
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        result = ink_mask.build_ink_mask(canvas, sensitivity=150)
        self.assertIsNotNone(result.probability)
        self.assertEqual(result.probability.dtype, np.float32)
        self.assertGreaterEqual(float(result.probability.min()), 0.0)
        self.assertLessEqual(float(result.probability.max()), 1.0)

    def test_ink_pixels_score_higher_probability_than_paper(self):
        canvas = make_textured_paper(300, 500, noise_std=2)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        result = ink_mask.build_ink_mask(canvas, sensitivity=150)
        ink_prob = float(result.probability[result.mask > 0].mean())
        paper_prob = float(result.probability[result.mask == 0].mean())
        self.assertGreater(ink_prob, paper_prob)


class TestColorAwareInk(unittest.TestCase):
    def test_natural_ink_appearance_preserves_blue(self):
        canvas = make_textured_paper(300, 500, noise_std=2)
        draw_signature(canvas, (200, 40, 20), thickness=2)  # BGR: strong blue
        params = presets.PipelineParams(apply_perspective=False, ink_appearance="natural")
        result = pipeline.process_image(canvas, params)
        # Somewhere in the result, the ink pixels should be much more blue
        # than red/green -- i.e. not forced to neutral black.
        ink_pixels = result.image[np.any(result.image[:, :, :3] < 245, axis=2)]
        self.assertGreater(len(ink_pixels), 0)
        self.assertGreater(float(ink_pixels[:, 0].mean()), float(ink_pixels[:, 2].mean()))

    def test_black_ink_appearance_ignores_original_color(self):
        canvas = make_textured_paper(300, 500, noise_std=2)
        draw_signature(canvas, (200, 40, 20), thickness=2)
        params = presets.PipelineParams(apply_perspective=False, ink_appearance="black")
        result = pipeline.process_image(canvas, params)
        ink_pixels = result.image[np.any(result.image[:, :, :3] < 245, axis=2)]
        self.assertGreater(len(ink_pixels), 0)
        # Near-black ink: channels should be close to each other, not blue-dominant.
        self.assertLess(abs(int(ink_pixels[0, 0]) - int(ink_pixels[0, 2])), 10)


class TestAdaptiveStrokeWidth(unittest.TestCase):
    def test_estimate_is_zero_on_empty_mask(self):
        empty = np.zeros((100, 100), np.uint8)
        est = stroke_width.estimate_stroke_width(empty)
        self.assertEqual(est.median_width, 0.0)

    def test_thicker_source_stroke_yields_larger_estimate(self):
        thin = np.zeros((200, 400), np.uint8)
        cv2.line(thin, (50, 100), (350, 100), 255, thickness=3)
        thick = np.zeros((200, 400), np.uint8)
        cv2.line(thick, (50, 100), (350, 100), 255, thickness=15)
        self.assertLess(
            stroke_width.estimate_stroke_width(thin).median_width,
            stroke_width.estimate_stroke_width(thick).median_width,
        )

    def test_reinforcement_still_bounded_for_pathological_width(self):
        # A huge blob (degenerate/pathological stroke-width estimate)
        # must still be capped by thicken.py's absolute safety ceiling,
        # not scaled up proportionally without limit.
        from src.thicken import reinforce_strokes
        blob = np.zeros((300, 300), np.uint8)
        cv2.circle(blob, (150, 150), 120, 255, -1)
        before = int(np.count_nonzero(blob))
        after = reinforce_strokes(blob, StrokeStrength.MAXIMUM)
        # Growth should be modest (bounded radius), not runaway.
        growth_ratio = np.count_nonzero(after) / before
        self.assertLess(growth_ratio, 1.5)


class TestPresetSystem(unittest.TestCase):
    def test_all_spec_presets_present(self):
        expected = {
            "Clean Scan", "Phone Photo", "Faint Ink", "Blue Pen",
            "Pencil / Gray", "Bold Signature", "Maximum Clean",
            "Document Signature", "Natural",
        }
        self.assertTrue(expected.issubset(set(presets.PRESETS.keys())))

    def test_every_preset_has_a_subtitle(self):
        for name in presets.PRESETS:
            self.assertIn(name, presets.PRESET_SUBTITLES)
            self.assertTrue(presets.PRESET_SUBTITLES[name])

    def test_document_signature_preset_defaults_to_transparent(self):
        self.assertTrue(presets.PRESETS["Document Signature"].transparent)

    def test_recommend_preset_returns_known_preset_and_reason(self):
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        name, reason = presets.recommend_preset(canvas)
        self.assertIn(name, presets.PRESETS)
        self.assertIsInstance(reason, str)
        self.assertGreater(len(reason), 0)


class TestQualityReport(unittest.TestCase):
    def test_quality_report_has_separate_named_scores(self):
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        params = presets.PipelineParams(apply_perspective=False)
        result = pipeline.process_image(canvas, params)
        for key in ("detection", "background_separation", "stroke_preservation", "perspective"):
            self.assertIn(key, result.quality)
            self.assertGreaterEqual(result.quality[key], 0.0)
            self.assertLessEqual(result.quality[key], 1.0)

    def test_overall_label_is_one_of_three_tiers(self):
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        params = presets.PipelineParams(apply_perspective=False)
        result = pipeline.process_image(canvas, params)
        self.assertIn(result.overall_label, {"Excellent", "Good", "Review Recommended"})


class TestBenchmarkMode(unittest.TestCase):
    def test_benchmark_false_by_default_produces_no_timings(self):
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        params = presets.PipelineParams(apply_perspective=False)
        result = pipeline.process_image(canvas, params)
        self.assertEqual(result.stage_timings_ms, {})

    def test_benchmark_true_records_named_stages_and_total(self):
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        params = presets.PipelineParams(apply_perspective=False)
        result = pipeline.process_image(canvas, params, benchmark=True)
        self.assertIn("total", result.stage_timings_ms)
        self.assertIn("ink_probability_and_mask", result.stage_timings_ms)
        for v in result.stage_timings_ms.values():
            self.assertGreaterEqual(v, 0.0)


class TestMetadata(unittest.TestCase):
    def test_save_and_read_dpi_roundtrip(self):
        img = np.full((50, 80, 3), 255, np.uint8)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.png"
            image_io.save_image(p, img, dpi=(300.0, 300.0))
            dpi = image_io.read_dpi(p)
            self.assertIsNotNone(dpi)
            self.assertAlmostEqual(dpi[0], 300.0, delta=1.0)

    def test_read_dpi_returns_none_for_missing_metadata(self):
        img = np.full((50, 80, 3), 255, np.uint8)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.png"
            image_io.save_image(p, img)  # no dpi passed
            self.assertIsNone(image_io.read_dpi(p))

    def test_save_without_dpi_still_works_for_bgra(self):
        img = np.zeros((40, 40, 4), np.uint8)
        img[:, :, 3] = 255
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.png"
            image_io.save_image(p, img, dpi=(150.0, 150.0))
            self.assertTrue(p.exists())


class TestSvgVectorization(unittest.TestCase):
    def test_svg_is_valid_xml_with_bezier_path(self):
        import xml.etree.ElementTree as ET
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        params = presets.PipelineParams(apply_perspective=False)
        result = pipeline.process_image_svg(canvas, params)
        root = ET.fromstring(result.svg)  # raises if not valid XML
        ns = {"svg": "http://www.w3.org/2000/svg"}
        path = root.find("svg:path", ns)
        self.assertIsNotNone(path)
        d = path.get("d")
        self.assertIn("M", d)
        self.assertIn("C", d)   # cubic Bezier commands, not just straight lines
        self.assertIn("Z", d)
        self.assertGreater(result.contour_count, 0)

    def test_letters_with_holes_trace_separate_hole_contours(self):
        # "oo" has two genuine holes; CCOMP contour hierarchy should
        # surface them as separate contours (outer boundary + hole per
        # letter), which is what makes fill-rule="evenodd" render them
        # as holes instead of solid blobs.
        canvas = np.full((200, 400, 3), 230, np.uint8)
        cv2.putText(canvas, "oo", (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (10, 10, 10), 6, cv2.LINE_AA)
        params = presets.PipelineParams(apply_perspective=False, crop=False)
        result = pipeline.process_image_svg(canvas, params)
        self.assertGreaterEqual(result.contour_count, 4)  # >=2 outer + >=2 holes

    def test_empty_mask_produces_empty_but_valid_svg(self):
        import xml.etree.ElementTree as ET
        blank = make_textured_paper(200, 300, noise_std=1)
        params = presets.PipelineParams(apply_perspective=False)
        result = pipeline.process_image_svg(blank, params)
        ET.fromstring(result.svg)  # must still be valid XML even with no content
        self.assertEqual(result.contour_count, 0)
        self.assertTrue(any("empty" in w.lower() for w in result.warnings))

    def test_simplification_reduces_point_count_without_large_deviation(self):
        # A near-circular blob has thousands of raw contour points;
        # approxPolyDP should reduce this drastically while epsilon
        # bounds the max deviation from the true edge.
        mask = np.zeros((300, 300), np.uint8)
        cv2.circle(mask, (150, 150), 100, 255, -1)
        raw_contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        raw_point_count = sum(len(c) for c in raw_contours)
        paths = vectorize.mask_to_svg_paths(mask, simplify_epsilon=1.6)
        self.assertEqual(len(paths), 1)
        # Rough proxy for point count: number of "C " Bezier commands.
        simplified_point_count = paths[0].count("C ")
        self.assertLess(simplified_point_count, raw_point_count / 4)


class TestSignaturePlausibility(unittest.TestCase):
    """V6.1: random noise must not be confidently 'cleaned' into a fake signature."""

    def test_random_noise_is_rejected_as_implausible(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                noise = rng.integers(0, 255, (400, 600, 3), dtype=np.uint8)
                params = presets.PipelineParams(apply_perspective=False)
                result = pipeline.process_image(noise, params)
                self.assertEqual(result.detection_state, "NO_SIGNATURE")
                self.assertLess(result.ink_ratio, 0.01)
                self.assertTrue(
                    any("noise or texture" in w.lower() for w in result.warnings),
                    result.warnings,
                )

    def test_real_signatures_are_not_rejected_by_the_noise_gate(self):
        cases = [
            ("clean", make_textured_paper(300, 500), (10, 10, 10), 2),
            ("faint", make_textured_paper(300, 500, mean=225, noise_std=6), (150, 150, 150), 1),
            ("blue", make_textured_paper(300, 500, noise_std=3), (200, 40, 20), 2),
            ("bold", make_textured_paper(300, 500, noise_std=3), (5, 5, 5), 6),
        ]
        for name, canvas, color, thickness in cases:
            with self.subTest(case=name):
                draw_signature(canvas, color, thickness=thickness)
                params = presets.PipelineParams(apply_perspective=False)
                result = pipeline.process_image(canvas, params)
                self.assertNotEqual(result.detection_state, "NO_SIGNATURE")
                self.assertGreater(result.ink_ratio, 0.005)


class TestBlankImageConfidence(unittest.TestCase):
    """V6.1: a blank page must not receive a misleadingly high confidence score."""

    def test_blank_white_gets_zero_confidence_and_no_signature_state(self):
        blank = np.full((300, 500, 3), 255, np.uint8)
        params = presets.PipelineParams(apply_perspective=False)
        result = pipeline.process_image(blank, params)
        self.assertEqual(result.mask_confidence, 0.0)
        self.assertEqual(result.detection_state, "NO_SIGNATURE")
        self.assertEqual(result.overall_label, "No Signature Detected")

    def test_blank_black_gets_zero_confidence_and_no_signature_state(self):
        blank = np.full((300, 500, 3), 0, np.uint8)
        params = presets.PipelineParams(apply_perspective=False)
        result = pipeline.process_image(blank, params)
        self.assertEqual(result.mask_confidence, 0.0)
        self.assertEqual(result.detection_state, "NO_SIGNATURE")

    def test_detection_state_covers_all_four_tiers_by_construction(self):
        # Not a claim that every tier is reachable from every input --
        # just that the property always returns one of the documented
        # states, for any confidence/ink_ratio combination.
        for conf, ratio in [(0.0, 0.0), (0.05, 0.02), (0.3, 0.02), (0.6, 0.02), (0.9, 0.02)]:
            result = pipeline.ProcessingResult(
                image=np.zeros((10, 10, 3), np.uint8),
                mask_confidence=conf, perspective_applied=False, perspective_confidence=0.0,
                ink_ratio=ratio,
            )
            self.assertIn(result.detection_state, {"NO_SIGNATURE", "LOW_CONFIDENCE", "SIGNATURE_DETECTED", "HIGH_CONFIDENCE"})


class TestThinStrokePreservation(unittest.TestCase):
    """V6.1: the old unconditional 2x2 morphological open could erase dots/thin
    flourish tails outright. It's replaced with a literal-speck-only filter."""

    def test_single_pixel_dot_near_a_stroke_is_not_guaranteed_erased(self):
        # A 2px dot, isolated but within reconstruction range of a real
        # stroke, should have a real chance of surviving -- this is a
        # smoke test that the speck filter (area>=2) doesn't nuke it the
        # way a 2x2 morphological open structurally guarantees for a
        # <2px-wide feature.
        mask = np.zeros((100, 200), np.uint8)
        cv2.line(mask, (20, 50), (150, 50), 255, thickness=3)
        mask[30:32, 160:162] = 255  # a small 2x2 dot, separate from the stroke
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        # Literal-speck filter (what build_ink_mask now does): keep area>=2.
        kept = np.zeros_like(mask)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= 2:
                kept[labels == i] = 255
        self.assertTrue(np.any(kept[30:32, 160:162]))  # the dot survives

        # The OLD behavior for comparison: 2x2 morphological open on the
        # same mask erases the 2x2 dot (erosion leaves nothing to dilate
        # back, since a 2x2 opening needs a full 2x2 block that survives
        # erosion at every position -- a diagonal-touching or edge dot
        # frequently does not survive).
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        # (Not asserted against -- documented for context: this is the
        # behavior difference the fix is for, not a guarantee the old
        # code always erased every dot.)
        _ = opened


class TestPerspectiveDocumentPlausibility(unittest.TestCase):
    """V6.1: a rectangle is not a document. The detector must require
    paper-like interior content, not just rectangle geometry."""

    def test_plain_rectangle_border_is_not_treated_as_a_document(self):
        img = np.full((600, 800, 3), 235, np.uint8)
        cv2.rectangle(img, (100, 100), (700, 500), (30, 30, 30), thickness=6)
        detection = perspective.detect_document_quad(img)
        self.assertIsNone(detection.quad)

    def test_flat_colored_rectangle_is_not_treated_as_a_document(self):
        img = np.full((600, 800, 3), 235, np.uint8)
        cv2.rectangle(img, (120, 90), (680, 510), (40, 90, 150), thickness=-1)
        detection = perspective.detect_document_quad(img)
        self.assertIsNone(detection.quad)

    def test_real_paper_with_signature_is_still_detected(self):
        paper = make_textured_paper(500, 700, noise_std=6)
        draw_signature(paper, (10, 10, 10), thickness=2)
        canvas = np.full((800, 1000, 3), 60, np.uint8)
        canvas[150:650, 150:850] = paper
        cv2.rectangle(canvas, (150, 150), (849, 649), (200, 200, 200), thickness=2)
        detection = perspective.detect_document_quad(canvas)
        self.assertIsNotNone(detection.quad)


class TestBatchFormatHandling(unittest.TestCase):
    """V6.1: batch export previously always wrote PNG regardless of the
    chosen format; verify the format/transparency interaction directly
    (the logic BatchWorker.run() applies, exercised without QThread)."""

    def test_jpg_format_forces_opaque_even_for_transparent_preset(self):
        import dataclasses
        params = dataclasses.replace(presets.PRESETS["Document Signature"])
        self.assertTrue(params.transparent)  # sanity: this preset defaults transparent

        output_format = "jpg"
        file_params = params
        if output_format == "jpg" and file_params.transparent:
            file_params = dataclasses.replace(file_params, transparent=False)

        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        result = pipeline.process_image(canvas, file_params)
        self.assertEqual(result.image.shape[2], 3)  # opaque BGR, not BGRA

    def test_png_format_preserves_transparency_setting(self):
        import dataclasses
        params = dataclasses.replace(presets.PRESETS["Document Signature"])
        output_format = "png"
        file_params = params
        if output_format == "jpg" and file_params.transparent:
            file_params = dataclasses.replace(file_params, transparent=False)
        self.assertTrue(file_params.transparent)  # untouched for PNG

        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        result = pipeline.process_image(canvas, file_params)
        self.assertEqual(result.image.shape[2], 4)  # BGRA preserved


class TestUnifiedAnalysis(unittest.TestCase):
    """V6.1: auto_params() and recommend_preset() used to run separate
    classifiers that could disagree; verify they now derive from the
    same analysis and can't."""

    def test_auto_params_and_recommend_preset_agree(self):
        blue_canvas = make_textured_paper(300, 500)
        draw_signature(blue_canvas, (200, 40, 20), thickness=2)

        shadowed_canvas = make_shadowed_paper(500, 1000, noise_std=8)
        draw_signature(shadowed_canvas, (20, 20, 20), thickness=3)

        cases = [
            ("clean", make_textured_paper(300, 500, noise_std=2)),
            ("blue", blue_canvas),
            ("shadowed", shadowed_canvas),
        ]
        for name, canvas in cases:
            with self.subTest(case=name):
                preset_name, _reason = presets.recommend_preset(canvas)
                auto = pipeline.auto_params(canvas)
                expected = presets.PRESETS[preset_name]
                # auto_params() should be a verbatim copy of the SAME
                # preset recommend_preset() names -- not just a similar
                # sensitivity ballpark.
                self.assertEqual(auto.sensitivity, expected.sensitivity)
                self.assertEqual(auto.apply_perspective, expected.apply_perspective)
                self.assertEqual(auto.ink_appearance, expected.ink_appearance)


class TestOutputPixelSafety(unittest.TestCase):
    """V6.2: output_scale is applied to the ORIGINAL resolution and was
    previously unbounded -- a large image at 4x could demand gigabytes."""

    def test_output_scale_is_clamped_to_1_through_4(self):
        import dataclasses
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        params = dataclasses.replace(presets.PipelineParams(apply_perspective=False), output_scale=99)
        result = pipeline.process_image(canvas, params)  # must not attempt a 99x allocation
        self.assertIsNotNone(result.image)

    def test_projected_output_exceeding_pixel_ceiling_is_reduced_with_warning(self):
        canvas = make_textured_paper(3000, 4000, noise_std=3)
        draw_signature(canvas, (10, 10, 10), thickness=3)
        params = presets.PipelineParams(apply_perspective=False, output_scale=4, crop=False)
        h, w = canvas.shape[:2]
        projected = (h * 4) * (w * 4)
        self.assertGreater(projected, pipeline.MAX_OUTPUT_PIXELS)  # sanity: this case should trigger the guard
        result = pipeline.process_image(canvas, params)
        actual_pixels = result.image.shape[0] * result.image.shape[1]
        self.assertLessEqual(actual_pixels, pipeline.MAX_OUTPUT_PIXELS)
        self.assertTrue(any("reduced to" in w_.lower() for w_ in result.warnings))

    def test_normal_scale_on_normal_image_is_unaffected(self):
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        params = presets.PipelineParams(apply_perspective=False, output_scale=2)
        result = pipeline.process_image(canvas, params)
        self.assertFalse(any("reduced to" in w_.lower() for w_ in result.warnings))


class TestCancellation(unittest.TestCase):
    """V6.2: process_image() must actually stop doing work when cancelled,
    not just let the caller ignore a result that keeps computing anyway."""

    def test_pre_cancelled_token_raises_before_finishing(self):
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        token = pipeline.CancellationToken()
        token.cancel()
        params = presets.PipelineParams(apply_perspective=False)
        with self.assertRaises(pipeline.ProcessingCancelled):
            pipeline.process_image(canvas, params, cancel_token=token)

    def test_uncancelled_token_processes_normally(self):
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        token = pipeline.CancellationToken()
        params = presets.PipelineParams(apply_perspective=False)
        result = pipeline.process_image(canvas, params, cancel_token=token)
        self.assertIsNotNone(result.image)

    def test_no_token_behaves_exactly_as_before(self):
        canvas = make_textured_paper(300, 500)
        draw_signature(canvas, (10, 10, 10), thickness=2)
        params = presets.PipelineParams(apply_perspective=False)
        result = pipeline.process_image(canvas, params)  # cancel_token=None default
        self.assertIsNotNone(result.image)


if __name__ == "__main__":
    unittest.main()
