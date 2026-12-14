# Changelog

## V5.1 — Core processing quality upgrade

This release implements the **V5.1 ("Core quality")** milestone of the
master upgrade spec: probability map, color-aware segmentation, deeper
faint-stroke/evidence protection, adaptive stroke width, better presets,
and race-condition protection. It does **not** implement V5.2 (full
Simple/Advanced/Expert UI redesign, before/after wipe slider, manual
perspective UI, visual crop tool, themes), V5.3 (golden-image regression
suite, benchmark mode, batch queue UI with thumbnails, metadata
controls), or V6 (SVG export). See "What was NOT done" below — this is a
deliberate scope decision, not an oversight, so the next pass has a
clear, honest starting point instead of a false "fully done" claim.

### Audit of the pre-V5.1 codebase

The V5 codebase (see README's own "Audit of V4" section for the V4→V5
history) was already solid: confidence-gated perspective correction,
morphological-reconstruction faint-stroke recovery, bounded stroke
dilation, QThread-based workers, EXIF handling, working-resolution
capping, and 14 targeted tests. Re-auditing it against the full V5.1-V6
spec found:

1. **No soft ink-probability representation.** `build_ink_mask` went
   straight from grayscale to two *binary* masks (strong/candidate).
   Real per-pixel confidence existed only implicitly in the threshold
   choice, not as a value you could inspect, blend, or use for scoring.
2. **No color-aware segmentation or ink-appearance option.** Everything
   ran on `cv2.COLOR_BGR2GRAY` immediately; blue ballpoint and pencil
   ink were treated identically to black ink, and output was always
   forced to a fixed near-black regardless of the source color.
3. **Stroke reinforcement used a fixed pixel-radius table**, not a
   percentage of the signature's own measured stroke width — a thick
   marker signature and a fine ballpoint one got the same "+2px" at
   "Medium," which reads very differently on each.
4. **No original-evidence protection layer.** A pixel the raw signal
   was highly confident about, but that fell just outside both
   hard-threshold masks, had no path back into the result.
5. **Only 5 presets, not named to match the spec's real-world
   scenarios** (no Blue Pen, Pencil/Gray, Document Signature, Natural).
6. **A single "confidence" number**, not the spec's separate
   detection/background/stroke/perspective indicators.
7. **Stale-result protection relied on always-disconnect-before-reconnect**,
   which works but isn't the explicit generation-ID protocol the spec
   asks for, and leaked one `QThread` object per run (no `deleteLater`).

### What changed in this pass

| Area | Before | Now |
|---|---|---|
| Ink representation | Binary strong/candidate masks only | `ink_mask.build_ink_probability()` — float32 0..1 map (darkness + local contrast + adaptive-threshold agreement), returned on every `InkMaskResult` |
| Evidence protection | None | Pixels with probability ≥0.62 are folded into the reconstruction marker directly, so high-confidence evidence can't be lost purely because both hard thresholds missed it |
| Color | Always grayscale in, always fixed near-black out | `ink_mask.estimate_ink_color()` (median original color under the mask) + `PipelineParams.ink_appearance` (`black` / `natural` / `custom`) resolved in `pipeline._resolve_ink_color` |
| Stroke reinforcement | Fixed px radius per strength (0/1/2/3/4 px) | `stroke_width.estimate_stroke_width()` (distance-transform ridge sampling) + relative growth (Light +15% / Medium +30% / Strong +50% / Maximum +70% of the signature's own median stroke width), still capped at a 4px absolute safety ceiling |
| Presets | 5, generic | 9, matching the spec's named scenarios (Clean Scan, Phone Photo, Faint Ink, Blue Pen, Pencil / Gray, Bold Signature, Maximum Clean, Document Signature, Natural), each with a one-line UI subtitle in `PRESET_SUBTITLES` |
| Smart preset selection | None | `presets.recommend_preset()` — analyzes brightness/contrast/blue-cast and returns `(preset_name, human_readable_reason)`; wired into "Recommended: X — reason" on image load |
| Quality report | One `confidence` float | `ProcessingResult.quality` dict: `detection`, `background_separation`, `stroke_preservation`, `perspective`, each 0..1, plus `overall_label` (`Excellent` / `Good` / `Review Recommended`) |
| Stale-result protection | Disconnect-before-reconnect | Explicit generation IDs: every `ProcessWorker` carries a `generation`; `finished_ok`/`failed` return it; the UI only applies a result if it's still the newest generation it dispatched. Workers are also `deleteLater()`-cleaned on finish. |
| Stroke-loss warning | None | If noise removal strips >50% of the originally-detected ink, a new warning suggests lowering Noise removal or switching to Faint Ink |

### What was NOT done in this pass (explicitly deferred, not silently skipped)

- **Full Simple/Advanced/Expert UI tiers** (spec #23) — the existing
  single-panel control layout was extended (new Ink Appearance control,
  recommendation banner) rather than restructured into three
  progressive-disclosure tiers.
- **Before/after wipe slider, 100%/zoom/pan, manual 4-corner perspective
  UI, visual crop/canvas tool, checkerboard preview background options,
  full export panel, saved user presets (JSON import/export), history/undo,
  keyboard shortcuts, theming** (spec #26-45) — none of these were
  touched; the app still uses the V5 side-by-side original/result panes.
- **Golden-image regression dataset, benchmark mode, batch queue UI with
  thumbnails/retry, metadata/EXIF-strip controls, Windows EXE metadata/icon
  polish** (spec #46, #51-52, #37-39, #42) — not implemented.
- **SVG vectorization** (spec #31) — intentionally deferred per the
  spec's own "reserve for a future version" guidance; no tracing code
  was added.
- **Custom ink color picker in the UI** — `ink_appearance="custom"` and
  `ink_color_bgr` exist in `PipelineParams` and are honored by the
  pipeline, but there's no color-picker dialog wired up yet; only "Pure
  Black" / "Natural Ink Color" are exposed as UI choices.
- **Actual compiled `Signara.exe`** — this environment
  cannot run PyInstaller against a Windows target; `build_windows.bat`
  is unchanged and still the documented path to produce it on a Windows
  machine with Python installed.

### Self-review of what WAS implemented

Per the spec's own repeated instruction to hostile-review before calling
something done:

- **Adaptive stroke width could, in principle, be fooled by a single
  giant blob** (e.g. a mis-segmented region) into estimating a huge
  median width and therefore a huge relative dilation. Verified this is
  actually blocked: `TestAdaptiveStrokeWidth::test_reinforcement_still_bounded_for_pathological_width`
  builds exactly that degenerate case and asserts growth stays under
  1.5×, because the 4px absolute ceiling in `thicken.py` sits underneath
  the relative computation regardless of what the estimate says.
- **The evidence-protection threshold (0.62) needed to not undo the
  perspective/noise safety work already in place.** Re-ran the full
  original 14-test suite unmodified after adding it — all still pass,
  including the perspective false-positive and pure-noise tests, so the
  new evidence path isn't pulling noise back in.
- **"Natural" ink appearance needed an actual color check, not just "it
  doesn't crash."** `TestColorAwareInk` draws a synthetically blue
  signature and asserts the exported pixels are blue-dominant under
  `natural` and neutral under `black` — this is a real color assertion,
  not a shape/existence check.
- **Not verified in this pass:** real scanned/photographed test images
  (all tests here use synthetic canvases, consistent with the existing
  V5 test suite's approach) — a follow-up pass with real sample photos
  (phone shadows, actual blue ballpoint, actual pencil) would be a more
  convincing quality bar than synthetic OpenCV-drawn text.

## V5.2 — UX layer

Builds on V5.1 with the highest-value items from the spec's "V5.2 UX"
milestone. Still deferred: manual 4-corner perspective UI, visual
crop/canvas tool, saved user presets (JSON import/export), and
history/undo — see updated "What was NOT done" below.

### What changed in this pass

| Area | Before | Now |
|---|---|---|
| Presets UI | Plain `QComboBox` | A row of self-describing, checkable preset buttons (name + one-line subtitle each), scrollable for the full 9+Custom set — spec #22's "communicate purpose, don't overwhelm with parameters." The combo box still exists (hidden) as the one source of truth so existing preset-application logic didn't need to change. |
| Before/after comparison | Static side-by-side panes only | New **Compare** dialog: a draggable wipe divider between Original and Result (spec #26), Space to instantly flip Original/Result (spec #27), Fit/100%/200%/400% zoom (spec #28), and a checkerboard/white/black/gray background switch for inspecting transparent-PNG edges (spec #29) |
| Export | One "Export PNG/JPG" button → plain save dialog | **Quick Export** (Ctrl+S, uses current on-screen settings) *and* a full **Export…** panel (Ctrl+Shift+S) with Format/Background/Resolution/Ink/Filename fields (spec #30) that re-renders with export-specific overrides without touching the live preview |
| Settings vs. image reset | One "Reset" that cleared everything | Split into **Reset Settings** (R — reverts controls to the active preset's defaults) and **Reset** (clears the loaded image), matching the spec #43 distinction |
| Keyboard shortcuts | None | Ctrl+O, Ctrl+S, Ctrl+Shift+S, Ctrl+B, R globally; Space/+/-/0/1 inside the Compare dialog (spec #44) |
| Theming | None | System / Light / Dark palette switch (spec #45) |

### What was NOT done in this pass (still deferred, tracked honestly)

- **Simple/Advanced/Expert progressive-disclosure tiers** (spec #23) —
  the control panel was extended, not restructured into three levels.
- **Manual 4-corner perspective correction UI, visual crop/canvas tool**
  (spec #15-18) — `apply_perspective`/AUTO-vs-OFF exists; MANUAL with
  draggable corners does not.
- **Saved user presets** (spec #21) — Save/Rename/Duplicate/Delete/
  Import/Export of custom JSON presets is not implemented; only the
  built-in 9 presets + Custom exist.
- **History/undo/redo** (spec #43) — no settings-history stack; Ctrl+Z
  is intentionally *not* bound to a shortcut rather than bound to a
  no-op (a fake-but-inert shortcut would be worse than none).
- **Full design system** (spec #45: custom typography/spacing/icon set)
  — theming here is a palette swap, not a from-scratch design pass.
- **Compare dialog does not live-update** — it's a snapshot of
  source/result at the moment it's opened; changing sliders behind it
  won't refresh it. Re-open to see a new comparison.
- **Zoom/pan is only available inside the Compare dialog**, not on the
  main window's side-by-side panes — those still scale-to-fit only.

### Self-review of what WAS implemented

- **Wipe compare is scale-to-fit, not pixel-registered.** Documented
  directly in `CompareWidget`'s docstring rather than glossed over:
  since cropping/perspective correction change the result's framing
  relative to the original, there's no shared pixel coordinate space
  between "before" and "after" once those are applied. The wipe still
  gives a meaningful visual comparison; it's just not sub-pixel aligned.
- **Checked the preset-button / hidden-combo dual-state doesn't drift.**
  Every code path that sets `preset_combo`'s text programmatically
  (`_on_preset_changed`, `_mark_custom_and_process`, `auto_clean`,
  `reset_settings`) was audited to also call `_sync_preset_buttons`, so
  the visible button row can't show a different preset than the combo
  actually holds.
- **`QShortcut` construction bug caught before shipping:** an initial
  draft used `QShortcut(seq, self, activated=fn)`, which is not a valid
  PySide6 constructor signature (there is no `activated` keyword arg) —
  would have raised at runtime the first time the window opened. Fixed
  to the `QShortcut(...); sc.activated.connect(fn)` pattern.
- **Not verified in this pass:** none of the new UI code has been
  exercised against a real PySide6/Qt runtime (this environment has no
  display and can't install PySide6), only syntax/AST-checked and
  manually traced. A real interactive smoke test (opening an image,
  dragging the wipe divider, exporting) has not happened yet and should
  be the first thing checked on an actual Windows/desktop machine.

## V5.3 — Production layer

Builds on V5.2. Implements the highest-value items from the spec's
"V5.3 Production" milestone: golden-image regression testing, benchmark
mode, a real batch queue UI, DPI/metadata handling, and Windows exe
polish (icon, version resource, About/Privacy dialog, DPI awareness,
minimum window size).

### What changed in this pass

| Area | Before | Now |
|---|---|---|
| Regression testing | 14→27→30 hand-written unit tests, no drift detection | `tests/synthetic.py` (shared golden-case generators, explicitly documented as synthetic, not real scans), `tests/generate_golden.py` (manual fixture regeneration script), `tests/test_golden_regression.py` (tolerance-based drift check against `tests/golden/golden_metrics.json`) — spec #51 |
| Benchmark mode | None | `pipeline.process_image(..., benchmark=True)` records per-stage wall-clock ms (perspective, ink mask, noise removal, stroke reinforcement, edge refinement, crop, composite, total) into `ProcessingResult.stage_timings_ms`; a "Benchmark" button surfaces this in the UI. Peak RAM is explicitly NOT measured (would need `psutil`, an extra dependency the spec itself says to avoid without a clear payoff) — spec #52 |
| Batch UI | `QProgressDialog` with an aggregate bar only | `BatchDialog`: per-file status list (waiting/processing/done/failed icons), live thumbnails, per-batch preset choice, configurable output suffix, Cancel, Retry Failed (re-runs only the failed subset), Open Output Folder — spec #37-39 |
| Metadata | Never read or written | `image_io.read_dpi()` / `save_image(..., dpi=...)` — the *only* metadata this app ever reads or writes is DPI (opt-in, for print-size accuracy); confirmed via grep that no networking-capable import exists anywhere in the codebase, so "images never leave this computer" in the new Privacy dialog is a verified claim, not copy — spec #42 |
| Privacy Center | Not implemented | `AboutDialog` — the offline-guarantees checklist from spec #41, plus version info |
| Windows polish | No icon, no version resource, no min size | Generated `assets/icon.ico` (multi-resolution) + `assets/icon_256.png`, `src/version.py` (single version source), `version_info.txt` (PyInstaller Windows version resource), `build_windows.bat` updated to pass `--icon`/`--version-file`, window minimum size (960×700), explicit `HighDpiScaleFactorRoundingPolicy.PassThrough` for crisp fractional display scaling — spec #46 |

### What was NOT done in this pass

- **Real sample-image regression corpus.** The golden-image tests use
  synthetic OpenCV-drawn cases (see `tests/synthetic.py`'s own
  docstring). This catches gross algorithmic regressions but is not a
  substitute for testing against real scanned/photographed signatures.
  Replacing/extending this with real samples is the single highest-value
  next step for genuine production confidence.
- **Peak RAM in Benchmark mode** — intentionally skipped; see table above.
- **Batch metadata/EXIF-strip toggle** distinct from DPI — since
  `save_image()` never embeds EXIF/GPS/camera metadata regardless of any
  setting (confirmed by design, not by a toggle), a separate "remove
  metadata" checkbox would control nothing real, so it wasn't added as
  a fake control. If DPI preservation is ever extended to also read/
  preserve other metadata fields, this should be revisited.
- **Full design-system icon set** (custom-drawn icons for every button,
  vs. the couple of decorative UI icons in the batch list here).
- **Simple/Advanced/Expert UI tiers, manual perspective corners, saved
  user presets, undo/history, SVG export, compiled EXE** — still
  deferred from V5.1/V5.2; unchanged in this pass.

### Self-review of what WAS implemented

- **Caught a real bug before it shipped, not after:** the initial batch
  thumbnail implementation sliced `result.image[:, :, :3]` directly on
  a BGRA transparent result. Because `_composite()`'s BGRA branch always
  fills the RGB channels with the ink color regardless of alpha (alpha
  alone carries the "is this pixel visible" information), that slice
  produced a *solid block of the ink color*, not the signature shape --
  confirmed by direct numpy inspection (`np.unique` on the resulting
  thumbnail pixels returned exactly 1 unique color). Fixed by
  compositing onto white using the alpha channel before downscaling,
  and re-verified (25 unique colors, i.e. an actual visible shape) with
  a standalone reproduction script before considering it fixed.
- **`LoadWorker`/`BatchWorker` signal signatures changed** (dpi added to
  `LoadWorker`; five new signals replace `BatchWorker`'s old
  `progress`/`file_failed` pair) as part of this pass. Re-grepped the
  whole UI file afterward for every call site of both to confirm no
  stale references to the old signatures remained, and confirmed no
  leftover references to the old `QProgressDialog`-based batch flow's
  now-deleted `_batch_dialog`/`_batch_worker`/`_batch_failures` state.
- **Privacy Center's "no cloud, no telemetry" claim was grepped, not
  assumed:** `grep -rniE "requests|urllib|socket|http\.client|httpx|
  aiohttp|ftplib|smtplib"` across the whole source tree returned zero
  matches, confirmed before writing the dialog's copy.
- **Not verified in this pass (same limitation as V5.2):** none of the
  new UI code (BatchDialog, AboutDialog, DPI checkbox, window
  icon/title) has run against a real Qt display -- syntax/AST-checked
  and manually traced only. The thumbnail-compositing *logic* was
  verified directly with numpy (bypassing Qt entirely), which is a
  stronger check than the UI-level code around it got.

## V6 — Advanced Signature Studio (partial)

Implements the one item from V6 that had a concrete, well-specified
algorithm in the spec: SVG vectorization (spec #31). The rest of V6
("advanced canvas tools", "advanced color handling", "professional
batch workflows", "optional offline ML benchmarking") is either already
substantially covered by V5.2/V5.3 (Compare dialog, Ink Appearance,
BatchDialog) or was left as future work — see "What was NOT done."

### What changed in this pass

- **`src/vectorize.py`** — implements the spec's own literal pipeline:
  clean mask → `cv2.findContours` (RETR_CCOMP, so letter holes like "o"/
  "a"/"e" are traced as separate hole contours, not solid blobs) →
  `cv2.approxPolyDP` curve simplification (bounded-deviation, not naive
  point-dropping) → Catmull-Rom-to-cubic-Bezier fitting (smooth curves,
  not a faceted polygon trace) → a single `<path fill-rule="evenodd">`
  SVG document.
- **`pipeline.process_image_svg()`** — reuses `process_image()`'s exact
  raster alpha channel (forcing `transparent=True` internally) rather
  than re-implementing crop/composite/ink-color-resolution a second
  time, so the traced shape is guaranteed identical to what the PNG
  export would show.
- **Export panel** — SVG added as a third format alongside PNG/JPG;
  Background/Resolution controls are disabled (not hidden-but-ignored)
  when SVG is selected, since a vector export has no raster resolution
  and always has a well-defined fill rather than a background mode.

### What was NOT done in this pass

- **Centerline/stroke-width vectorization.** This traces the *filled
  outline* of the mask (correct for a signature that will be stamped/
  filled in a PDF, which is the common use case), not a single-path
  centerline a plotter or calligraphy tool would want. Documented
  directly in `vectorize.py`'s own module docstring as a real, deliberate
  scope limitation, not an oversight.
- **Advanced canvas tools** (visual crop handles, live aspect-ratio
  preview, Custom canvas mode) — still just the existing Tight-crop
  toggle + padding slider from V5.1.
- **Offline ML benchmarking** — no ML model was ever introduced in any
  pass (correctly, per the spec's own "do not add AI unless it
  provides measurable quality improvement" instruction, and classical
  CV was never shown to be insufficient) — there is nothing to
  benchmark. Not a gap, a consequence of following spec #59 as written.
- **SVG option in the batch dialog** — `BatchDialog`/`BatchWorker` still
  only produce PNG; SVG export is single-image-only via the Export panel.

### Self-review of what WAS implemented

- **The evenodd-hole claim was verified, not assumed:** a synthetic "oo"
  test case asserts `contour_count >= 4` (2 outer + 2 holes) rather than
  just checking the SVG parses. A tracer that flattened holes into solid
  blobs would still produce valid XML and would have passed a weaker
  "is it valid SVG" test.
- **The "curve simplification bounded by epsilon" claim was verified
  quantitatively:** a synthetic circle's raw contour point count is
  compared against the simplified Bezier command count and asserted to
  be at least 4x smaller — not just "some numbers changed."
- **The empty-mask case was explicitly tested** (blank paper → 0
  contours, still-valid XML, and a warning) — an easy edge case to miss
  when the entire rest of the pipeline assumes "there is a signature
  here."
- **Not verified:** SVG export has not been opened in an actual vector
  editor (Inkscape/Illustrator) or browser to visually confirm the
  Bezier curves look right and the evenodd fill renders holes
  correctly. XML-validity and contour-count assertions are a real check
  but are not the same as a human looking at the rendered curve
  smoothness. This should be the first thing checked by hand on a real
  machine, alongside the still-outstanding "never run against a real
  Qt display" limitation from V5.2/V5.3.

## V6.1 — Hostile review response (detection & reliability fixes)

An external hostile-review audit of the V6 build found several real,
confirmed bugs -- this release fixes the ones verified as genuine
(re-tested against the actual code, not taken on faith) and documents
which findings were addressed vs. deferred.

### Verified and fixed

| # | Finding | Verified? | Fix |
|---|---|---|---|
| P0 | Random noise produces large false-positive "ink" regions with no warning | **Confirmed** (measured 20.5% ink coverage, 0.475 confidence, no warning on a real random-noise array) | New signature-plausibility gate in `ink_mask.build_ink_mask()`: rejects input as noise-like using significant-components-per-1000-ink-pixels (real signatures: 0.6-2.2; random noise: ~25, a >10x gap) combined with max-component-size and average-component-size checks. Rejected input now returns an empty mask, 0.05 confidence, and an explicit warning, rather than a confidently "cleaned" noise blob. |
| P0 | Perspective correction warps non-document rectangles (book covers, plain borders) | **Confirmed** (a plain rectangle border scored 0.847, a flat colored rectangle scored 0.533, both above the old 0.72 threshold) | Added a 5th scoring signal, interior content-density (Canny edge density inside the candidate quad, eroded inward) -- a rectangle border or a flat colored surface has near-zero interior edge density even when it's perfectly rectangular; real paper (with or without a signature) measures roughly 2-3x higher. Threshold raised 0.72 → 0.78. Both audit test cases now correctly rejected; real paper-with-signature still detected. |
| P0 | Blank images get misleading ~62% confidence ("Good") | **Confirmed exactly** (blank white AND blank black images both measured 0.620 confidence, label "Good", while simultaneously emitting a contradictory "very little ink detected" warning) | Root cause: the old confidence formula's "ink ratio close to the ~3% a typical signature occupies" term scored 0% ink as *nearly as good* as typical signature density, since 0 is numerically close to 0.03. Fixed with an explicit near-zero floor: ink_ratio < 0.0005 now returns confidence 0.0 directly, bypassing the geometry-based heuristic entirely. Also added an explicit `detection_state` property (`NO_SIGNATURE`/`LOW_CONFIDENCE`/`SIGNATURE_DETECTED`/`HIGH_CONFIDENCE`) per the audit's suggestion, and `overall_label` now returns "No Signature Detected" for the `NO_SIGNATURE` state instead of a percentage-based label. |
| P0 | `reset()` doesn't invalidate in-flight workers | **Confirmed as a real code gap** (reset() cleared `self.source`/`self.result` without bumping `self._generation`) | `reset()` now bumps `self._generation` before clearing state, so a worker already in flight when Reset is pressed can no longer repopulate the UI after the fact. |
| P0 | `LoadWorker` has no generation-ID protection (unlike `ProcessWorker`) | **Confirmed as a real code gap** | `LoadWorker` now carries a `generation` int exactly like `ProcessWorker`, emitted with both `finished_ok` and `failed`; `_on_loaded`/`_on_load_failed` discard stale generations. Opening image B before image A finishes loading can no longer let A's late result overwrite B. |
| P0 | No safe shutdown -- workers not cancelled/waited on window close | **Confirmed as a real code gap** (no `closeEvent()` existed at all) | Added `MainWindow.closeEvent()` (bumps generation, then bounded `wait()` on any running load/process worker) and `BatchDialog.closeEvent()` (cancels + waits on the batch worker). Bounded waits (3-5s) so a stuck worker can't hang application exit indefinitely. |
| P1 | Unconditional 2x2 morphological opening can destroy thin strokes/dots | **Confirmed as a real design flaw** (a 2x2 open structurally cannot preserve anything narrower than 2px in some direction, and ran regardless of the user's Noise removal setting) | Replaced with a literal-connected-component-area filter (keep area >= 2px) -- this can't structurally erase a whole thin stroke or a small dot the way a morphological open does. |
| P1 | Batch export always writes PNG regardless of chosen format | **Confirmed** (`BatchWorker` hardcoded `.png` and never looked at a format setting) | `BatchWorker` now accepts `output_format` ("png"/"jpg"); `BatchDialog` exposes a Format combo; JPG output correctly forces `transparent=False` per-file (verified directly: the "Document Signature" preset, which defaults to transparent, produces a 3-channel opaque image when the batch format is JPG). |
| P1 | `auto_params()` and `recommend_preset()` use separate, disagreeing analysis | **Confirmed as a real design flaw** (different thresholds: `std < 30` in one, `std < 35` in the other -- a borderline image could get genuinely different verdicts from "Auto Clean" vs. the "Recommended: X" banner) | New `src/analysis.py` with a single `analyze_image()`; `recommend_preset()` and `auto_params()` are now both thin wrappers around it, and `auto_params()` returns a verbatim copy of the exact preset `recommend_preset()` names (verified with a test asserting field-for-field equality, not just "similar"). |

### Investigated, not changed (deferred with reasoning)

- **"Final alpha should be probability-driven, not binary-mask-driven"**
  (P1, architecture). This is a legitimate, larger architectural
  suggestion -- routing the probability map through to the final alpha
  composite instead of thresholding to binary mid-pipeline -- but it's a
  substantially bigger change (touches crop, stroke reinforcement, and
  composite) than the other items here, and doing it hastily risks
  reintroducing exactly the kind of regression this release is trying to
  fix. Deferred to a dedicated pass rather than rushed in alongside
  detection-safety fixes.
- **Real-world benchmark corpus** (Phase 5 of the audit's suggested
  plan) -- still not done; every test in this project remains synthetic
  (see `tests/synthetic.py`'s own docstring). This is unchanged from
  every prior release's stated limitation and remains the single
  highest-value next step.

### Self-review of this pass specifically

- **The plausibility-gate fix was wrong on the first attempt, and I
  caught it before shipping, not after:** initial thresholds (calibrated
  against the *old* 2x2-opened mask's tiny-fragment noise signature)
  were reused after removing the 2x2 opening -- but without that opening,
  reconstruction bridges adjacent noise pixels into much larger blobs
  (measured: ink coverage jumped from 5.9% to 32.7% on the same random
  array once the opening was removed), so the old thresholds no longer
  triggered at all. Caught by re-running the exact same measurement
  script after the "fix" and seeing the noise case had gotten *worse*,
  not better. Recalibrated using a genuinely scale-invariant signal
  (components-per-1000-ink-pixels) instead of raw size thresholds, and
  re-verified against 5 different random-noise seeds plus 6 real-signature
  variants before considering it settled.
- **Every fix in the table above was reproduced against the actual code
  first** (a runnable script confirming the reported number or behavior)
  **before being "fixed"** -- not applied on the strength of the audit's
  written description alone. The blank-image case matched the audit's
  reported number almost exactly (0.620 vs. their ~0.62); the noise case
  did not (this codebase measured ~20-33% ink coverage / 0.2-0.5
  confidence depending on exact mask state, vs. the audit's reported
  ~29-30%/0.61) -- close enough to be the same underlying bug, but the
  exact figures were re-measured rather than copied.
- **Not verified:** the audit itself was UI/interaction-testing-focused
  in places (rapid-open race, shutdown behavior) that, like every UI
  claim in this project since V5.2, could only be fixed and reasoned
  about from source -- not exercised against a real running app, for the
  same no-display-available reason noted in every prior release.

### Test suite

49/49 passing (48 from V6 + 1 net: several new test classes added --
`TestSignaturePlausibility`, `TestBlankImageConfidence`,
`TestThinStrokePreservation`, `TestPerspectiveDocumentPlausibility`,
`TestBatchFormatHandling`, `TestUnifiedAnalysis` -- covering every fix
in the table above): `python -m unittest discover -s tests -v`

---

## V6.2 — Production hardening (second hostile-review response)

A second external audit reviewed the actual V6.1 ZIP (not just the
prior findings) and confirmed most V6.1 fixes held, while identifying
new P0 safety issues. This release addresses the P0 items and two of
the P2 items; the rest are explicitly deferred below.

### Verified and fixed

| # | Finding | Verified? | Fix |
|---|---|---|---|
| P0 | `worker.wait(timeout)` timing out doesn't stop the thread -- V6.1's "safe shutdown" only bounded how long the GUI waited | **Confirmed as a real gap**: V6.1's `closeEvent()` called `wait()` with no prior cancellation request at all | Added `pipeline.CancellationToken` / `ProcessingCancelled`: `process_image()` now checks a token between every pipeline stage (perspective, mask, noise removal, stroke reinforcement, edge refinement, crop) and raises to stop early. `ProcessWorker.cancel()` sets the token. `closeEvent()` now calls `cancel()` *before* the bounded `wait()`, so the wait has something real to wait for instead of hoping the timeout is long enough. |
| P0 | `ProcessWorker` has no cancellation -- superseded processing keeps running, wasting CPU | **Confirmed as a real gap** (generation IDs only suppressed the stale *result*, never stopped the *computation*) | `_run_pipeline()` now calls `cancel()` on the previous worker before starting a new one. Verified directly: `pipeline.process_image()` with a pre-cancelled token raises `ProcessingCancelled` before completing (test asserts this), and an uncancelled token processes normally with no behavior change. |
| P0 | `MAX_INPUT_DIMENSION` alone doesn't bound total pixel count (a 12000x12000 image = 144MP passes it) | **Confirmed by direct calculation**, then verified with a real file: an 8000x6300 (50.4MP) PNG was actually generated on disk and confirmed rejected by `load_image_bgr()`, while staying under the 12000px dimension cap | Added `image_io.MAX_INPUT_PIXELS = 50_000_000`, checked independently of the existing dimension check. |
| P0 | `output_scale` is applied to the ORIGINAL resolution with no ceiling -- a large image at 4x could demand gigabytes | **Confirmed by direct calculation** (12000x12000 at 4x = 48000x48000 = ~2.3 billion pixels) | Added `pipeline.MAX_OUTPUT_PIXELS = 80_000_000`. `process_image()` now clamps `output_scale` to 1-4 defensively (regardless of what the UI exposes) and further reduces it with a warning if the projected `(w*scale) x (h*scale)` would exceed the ceiling -- verified with a real 3000x4000 test image at a requested 4x, confirming both the warning and the actual output pixel count staying under the limit. |
| P2 | Benchmark mode ran `pipeline.process_image()` directly on the GUI thread, unlike every other processing path | **Confirmed** (a direct, un-threaded call in `run_benchmark()`) | Reuses `ProcessWorker` (now accepting a `benchmark` flag) instead of a bespoke blocking call; result delivered via `_on_benchmark_result` like any other worker signal. |
| P2 | Batch cancellation didn't report cancelled files -- e.g. "3 succeeded, 0 failed" after cancelling 7 of 10, silently dropping what happened to the other 7 | **Confirmed as a real gap** (`BatchWorker` had no concept of "cancelled" distinct from "never reached") | `BatchWorker` now emits `file_cancelled` for every not-yet-started file when cancelled mid-run, and `finished_all` carries an explicit `cancelled_count` third argument. `BatchDialog` shows a "○ Cancelled -- never started" row and includes the count in the summary. |

### Investigated, not changed (deferred with reasoning)

- **The 40-iteration reconstruction cap** (P1) -- a legitimate concern
  (an extremely long faint-stroke chain could theoretically exceed it),
  but changing the core reconstruction algorithm's convergence behavior
  needs its own dedicated before/after benchmark against real
  long-stroke signatures, not a quick change bundled into a safety-fix
  release. Unchanged in this pass.
- **Binary noise-gate → suspicion score** (P1) -- the audit's concern
  (dotted/decorative/broken-pen signatures could resemble the noise
  gate's fragmentation signature) is reasonable, but softening a
  reject/accept gate into a continuous score changes behavior in ways
  that need real dotted/decorative signature examples to validate
  against, not just synthetic ones. Unchanged; the current binary gate's
  thresholds remain calibrated only against the synthetic cases in
  `tests/synthetic.py`.
- **Stronger document-detection edge/parallel-side geometry** (P1) --
  a real improvement over the current interior-content heuristic, but a
  materially larger change to `perspective.py` than a hardening pass
  should absorb. Unchanged.
- **SVG rasterize-and-compare (IoU) testing** (P1) -- a genuinely better
  test than "is this valid XML," but requires a rasterizer dependency or
  hand-rolled scanline fill this pass didn't have room for. Unchanged;
  `tests/test_pipeline.py`'s `TestSvgVectorization` remains structural
  (contour count, XML validity, simplification ratio) rather than
  pixel-comparison-based.
- **Batch filename-collision protection, batch SVG, batch DPI
  preservation** (P1/P2) -- all real, reasonable asks; none implemented
  this pass. Batch still writes `{stem}{suffix}.{ext}` with no collision
  check, PNG/JPG only, and no DPI passthrough.
- **Natural-color estimation from high-probability core pixels only**
  (P2) -- currently samples the whole mask; restricting to
  probability > 0.75 pixels would likely be more robust against
  antialiased-edge contamination, but wasn't validated this pass.
- **Real-world (non-synthetic) test corpus** -- still the single
  largest gap, unchanged across every release. Both external audits
  have now independently converged on this as the top remaining
  priority; it has not been started.

### Self-review of this pass specifically

- **A real syntax error was caught before shipping, not after:** an
  escaped-quote typo (`\"\"\"` instead of `"""`) in a `ui/worker.py`
  docstring produced an actual `SyntaxError` -- and the full 57-test
  suite reported green anyway, because none of this project's tests
  import anything under `ui/`. Caught only because `py_compile` is run
  as a separate explicit step every time, independent of the test
  suite. This is a concrete illustration of this project's standing
  "UI code is never actually verified" limitation, not a new one --
  worth flagging precisely because it's easy to feel reassured by "57
  tests pass" and forget it says nothing about `ui/main_window.py` or
  `ui/worker.py`.
- **The output-pixel-ceiling test was deliberately sized to actually
  trigger the guard**, not just exercise the code path: the test
  computes `(h*scale) * (w*scale)` and asserts it exceeds
  `MAX_OUTPUT_PIXELS` *before* calling `process_image()`, so a future
  change to the constant that silently made the guard unreachable would
  fail the test's own sanity check, not just the main assertion.
- **The input-pixel-limit test uses a real file on disk**, not a mocked
  size -- generating an actual 50.4MP PNG (confirmed to take ~1.3s) so
  the test exercises the exact `PIL.Image.open().size` code path
  `load_image_bgr()` actually runs, rather than testing a helper
  function that isn't in the real load path.
- **Not verified:** identical caveat to every prior release --
  `ProcessWorker.cancel()`, `closeEvent()`'s cancel-then-wait sequence,
  and `BatchDialog`'s cancelled-row display have not run against a real
  Qt display. The underlying `CancellationToken`/`ProcessingCancelled`
  logic they depend on IS verified (pure Python, tested directly), but
  the Qt-level wiring around it is traced by reading, not observed
  running.

### Test suite

57/57 passing (49 from V6.1 + 8 new: `TestOutputPixelSafety` x3,
`TestCancellation` x3, plus 2 new `TestImageIO` cases for the pixel
limit): `python -m unittest discover -s tests -v`

---

## Overall status after V5.1 → V6.2

What exists and is tested: ink probability map, color-aware/adaptive
segmentation, a signature-plausibility gate (rejects random noise),
document-vs-rectangle-aware perspective detection, explicit detection
states (NO_SIGNATURE/LOW_CONFIDENCE/SIGNATURE_DETECTED/HIGH_CONFIDENCE),
9 named presets + a single unified analysis feeding both Auto Clean and
preset recommendation, quality report, generation-ID race protection
(covering image load, processing, and Reset), real cooperative
cancellation (not just result-ignoring), input/output pixel-count safety
ceilings independent of the dimension cap, safe shutdown that actually
cancels before waiting, Compare wipe dialog, real export panel
(PNG/JPG/SVG), batch export with a real format choice and explicit
cancelled-file reporting, split Reset Settings/Reset, keyboard shortcuts,
theming, golden-image regression scaffold, benchmark mode (off the GUI
thread), batch queue UI with thumbnails/retry, DPI metadata, Windows
icon/version resource, Privacy/About dialog, and SVG vectorization.

What's explicitly still not done, tracked honestly across every pass
above rather than claimed complete: Simple/Advanced/Expert UI tiers,
manual 4-corner perspective UI, visual crop/canvas tool, saved user
presets (JSON import/export), undo/history, centerline SVG
vectorization, probability-driven (rather than binary-mask-driven) final
alpha compositing, the 40-iteration reconstruction cap (unchanged since
V6), a continuous noise-suspicion score (the gate remains binary),
stronger geometric document detection, SVG rasterize-and-compare
testing, batch filename-collision protection/SVG/DPI, a real
(non-synthetic) regression image corpus, and an actually-compiled
`Signara.exe` (this environment cannot run PyInstaller for a Windows
target).

**Single biggest open risk, unchanged across every release so far:**
none of the UI/Qt-dependent code across V5.2/V5.3/V6/V6.1/V6.2 has ever
run against a real display in this environment — only syntax-checked,
AST-parsed, and manually traced. V6.2 found a concrete example of why
that matters: a real `SyntaxError` in `ui/worker.py` was caught only by
a separate `py_compile` step, NOT by the 57-test suite, because no test
imports anything under `ui/`. The underlying algorithmic/safety logic in
`src/` (cancellation, pixel limits, detection gates) IS directly
verified with real Python execution; the Qt wiring around it is not. A
real interactive pass on an actual Windows/desktop machine remains the
necessary next step before trusting this as "done."

**Second-biggest open risk, also unchanged and now flagged by two
independent audits:** every test in this project, including all 57
current ones, runs against synthetic OpenCV-drawn images. A
non-synthetic test corpus (real scans, real phone photos, real ink of
various colors/pressures, real messy paper) is the single highest-value
next step, ahead of any further feature work.

To (deliberately, manually) refresh the golden baseline after a
reviewed algorithm change: `python tests/generate_golden.py`


