# Signara

> **V6.2 update — production hardening (second hostile-review
> response):** real cooperative cancellation (processing now actually
> stops when superseded or on shutdown, not just "ignored" via
> generation IDs), input AND output pixel-count safety ceilings
> (independent of the existing dimension cap — closes a gap where a
> 12000×12000 image, or a 4× export on a large image, could demand
> gigabytes), Benchmark mode moved off the GUI thread, and batch
> cancellation now correctly reports cancelled files instead of
> silently dropping them from the count.
>
> On top of V6.1 (random-noise rejection, blank-image confidence fix,
> perspective false-positive fix, race-condition fixes), V6 (SVG
> vectorization), V5.3 (regression tests, batch queue UI, DPI metadata,
> Windows polish), V5.2 (Compare wipe dialog, export panel, shortcuts,
> theming), and V5.1 (ink probability map, adaptive stroke
> reinforcement, 9 named presets).
>
> `CHANGELOG.md`'s V6.2 section documents exactly what was
> verified-and-fixed vs. investigated-and-deferred, plus a real
> `SyntaxError` in the UI layer that was caught only by a separate
> compile step — not by the 57-test suite, since no test imports
> anything under `ui/`. The "Overall status" section at the bottom has
> the full scorecard. **Two independent hostile-review passes now agree
> the single biggest remaining gap is a non-synthetic test corpus** —
> every test in this project still runs against synthetic, OpenCV-drawn
> images. That, plus an actual interactive run on a real Windows
> machine (no UI/Qt code here has ever executed against a real
> display), are the two things that matter more than any further
> feature work right now.

Offline Windows desktop app that turns a photo or scan of a handwritten
signature into a clean digital signature (white or transparent
background). 100% local: no server, no cloud calls, no account, no
telemetry, no runtime internet dependency.

This is an upgrade of "Signara V4." V4 was a single
`app.py` file with a working but fragile pipeline. This version keeps the
same core purpose and stays a small, dependency-light desktop app, but
rewrites the image-processing pipeline and hardens the parts most likely
to either destroy a real signature or crash on real-world input.

---

## Audit of V4 — what was wrong

1. **No faint-stroke recovery.** V4 built its ink mask with
   `bitwise_and(global_threshold, adaptive_threshold)`. Any pixel that
   failed *either* threshold was gone, with no way to recover a weak
   stroke connected to strong ink. This is the single most direct cause
   of "faint signature loses strokes."
2. **Perspective correction had no confidence check.** Any 4-point
   contour covering >35% of the frame was warped, unconditionally. On a
   textured desk, shadow, or even random noise, this can (and in testing,
   did) misfire and warp a good signature. See below — this was also true
   of the *rewritten* first-draft detector during testing, see "Bugs
   found and fixed during this rewrite."
3. **Stroke thickening was raw global dilation** tied directly to an
   8-level slider, with no bound. At the high end it reliably closes
   loops and merges adjacent letters — redrawing the signature rather
   than reinforcing it.
4. **No EXIF handling.** `cv2.imread` ignores EXIF orientation, so
   photos taken with a phone held sideways silently loaded rotated.
5. **No large-image safeguard.** A 40MP scan/photo would run every
   blur/threshold/morphology stage at full resolution, risking memory
   exhaustion or a multi-second UI freeze (the whole pipeline ran
   synchronously on the GUI thread).
6. **Everything ran on the GUI thread**, including batch processing
   (masked with `QApplication.processEvents()` calls, which reduces but
   doesn't eliminate freezing and provides no real cancellation).
7. **Batch mode swallowed errors silently** (`except Exception: pass`)
   with no per-file error reporting.
8. **JPG export could silently misbehave** — no explicit handling of a
   4-channel array written to a `.jpg` path.
9. **No tests**, no confidence/quality signal, no presets, monolithic
   246-line single file mixing UI and image processing.

## What changed

| Area | V4 | This version |
|---|---|---|
| Faint ink | Hard AND of two thresholds, no recovery | Strong/candidate dual-mask + morphological reconstruction (see below) |
| Perspective | Any big 4-gon warped | Multi-signal confidence score, warps only above threshold, never blindly |
| Thickening | Unbounded dilation via 0-8 slider | Bounded radius (max 4px at working resolution) via named strength presets |
| Large images | None | Capped "working resolution" for all expensive stages; final output can still be full original resolution |
| Threading | Synchronous on GUI thread | `QThread` workers for load / single process / batch, with cancellation |
| Batch errors | Silently swallowed | Per-file try/except, error list, success/fail summary dialog |
| EXIF | Ignored | Corrected via Pillow (`ImageOps.exif_transpose`) |
| JPG + alpha | Undefined | Alpha explicitly flattened onto white before JPG write |
| Presets | None | Clean Scan / Phone Photo / Faint Ink / Bold Signature / Maximum Clean / Custom |
| Auto mode | None | `auto_params()` estimates a starting configuration from image statistics |
| Confidence | None | Mask + perspective confidence surfaced in the status bar |
| Tests | None | `tests/test_pipeline.py`, 14 tests targeting the specific failure modes above |
| Structure | 1 file | `src/` (processing) + `ui/` (PySide6) |

### Faint-stroke recovery (the core algorithmic change)

Instead of one strict mask, the pipeline builds two:

- **STRONG mask** — a conservative threshold; pixels we're confident are ink.
- **CANDIDATE mask** — a much more permissive threshold that also catches
  faint ink, but inevitably some paper texture/noise too.

Faint strokes are recovered with **morphological reconstruction by
dilation**: the strong mask is grown outward one step at a time, with
every growth step clipped to the candidate mask, until it stops changing.
A weak pixel is included *only if it's reachable from confirmed ink
through a path that stays inside the permissive mask* — i.e., only if
it's structurally continuous with real handwriting. An isolated noise
speck in the candidate mask that never touches strong ink is never pulled
in. This is a standard, well-defined CV technique (not a heuristic blur),
implemented in `src/ink_mask.py::_reconstruct_by_dilation`.

### Perspective correction confidence scoring

`src/perspective.py` scores each candidate quadrilateral on four
independent signals — frame coverage, convexity, corner-angle regularity,
and aspect-ratio sanity — and only warps above a fixed threshold
(`CONFIDENCE_THRESHOLD = 0.72`). Below that, the original image is
returned untouched and a warning is surfaced in the UI status bar instead
of silently accepting a possibly-bad warp.

### Bugs found and fixed during this rewrite (self-critique in practice)

Per the spec's self-critique requirement, here's what testing actually
caught, not just what was designed for:

- **A pure-random-noise image was detected as a document with 99.9%
  confidence and warped.** Cause: Canny + dilate on noisy full-frame
  images can fuse edge activity along the *image's own border* into one
  blob whose contour is essentially the photo's own rectangle — which
  scores perfectly on coverage/angle/convexity/aspect despite being
  nothing. Fixed by rejecting any candidate quad whose bounding box
  touches all four image edges (`src/perspective.py`, see the
  `touches_all_edges` check). This is exactly the class of bug the spec
  warned about ("false perspective detection can destroy a perfectly
  good signature") and it was caught by the required self-review/test
  pass, not the initial design — kept here as a record of what to watch
  for if you extend the detector further.
- Verified separately: 5 different random-noise images and a "textured
  paper, no real document edge" synthetic image all correctly result in
  `applied=False` after the fix (`tests/test_pipeline.py::TestPerspectiveSafety`).

### Why no local AI/ONNX model was added

Per the spec's guidance to evaluate AI honestly rather than add it for
marketing: a classical CV pipeline (illumination normalization + dual
threshold + morphological reconstruction) already handles the stated
failure cases (faint ink, uneven lighting, shadows, textured paper)
without any model weights to bundle, no ONNX runtime dependency, and no
startup/RAM cost. A segmentation model could plausibly do better on
extreme cases, but would add tens of MB to the EXE, meaningful startup
latency, and a new place for the "must run fully offline" requirement to
be violated by accident. Given the classical pipeline meets the quality
bar in testing, it's the better tradeoff here — this can be revisited if
real-world use turns up cases it can't handle.

---

## Project structure

```
Signara/
  app.py                  # entry point
  src/
    image_io.py            # EXIF-safe load, large-image cap, JPG-alpha-safe save
    perspective.py          # confidence-gated document detection + warp
    ink_mask.py             # ink/paper segmentation + faint-stroke recovery
    thicken.py               # bounded stroke reinforcement
    crop.py                   # content-aware cropping
    presets.py                 # named quality presets
    pipeline.py                 # orchestrates the above; ProcessingResult w/ confidence + warnings
  ui/
    main_window.py           # PySide6 window: presets, controls, before/after preview
    worker.py                 # QThread workers (load / process / batch) — GUI thread never blocks
  tests/
    test_pipeline.py          # 14 tests covering the failure modes above
  requirements.txt
  requirements-dev.txt        # + pytest
  build_windows.bat
```

## Running from source

```
pip install -r requirements.txt
python app.py
```

In a headless Linux environment such as Codespaces, `python app.py`
automatically starts a browser interface on port 8000 instead of
requiring a graphical desktop. Open it from the VS Code Ports panel.

You can also select the interface explicitly:

```
python app.py --web --host 0.0.0.0 --port 8000
python app.py --gui
```

## Running the tests

No extra dependency needed (uses stdlib `unittest`):

```
python -m unittest discover -s tests -v
```

Or, with `pytest` installed (`pip install -r requirements-dev.txt`):

```
pytest tests/ -v
```

## Building the Windows EXE

On a Windows machine with Python 3.10+ installed:

```
build_windows.bat
```

This installs dependencies, runs the test suite, and packages a
standalone `dist\Signara.exe` with PyInstaller. The resulting
EXE:

- launches without Python installed,
- runs fully offline (no internet requirement, no account, no API key),
- requires no server or cloud service.

## Creating the Windows installer

Install [Inno Setup 6](https://jrsoftware.org/isdl.php), then run:

```
build_installer.bat
```

The script requires `dist\Signara.exe` and creates a per-user installer at:

```
installer\Signara-Setup-5.3.0.exe
```

Running `build_windows.bat` also attempts to build the installer after
the standalone executable is packaged.

Note: `requirements.txt` uses `opencv-python-headless` rather than
`opencv-python`. Both provide identical image-processing functionality;
`opencv-python` additionally bundles its own Qt binaries for its optional
GUI windows (which this app doesn't use, since PySide6 provides the UI).
Bundling both can cause PyInstaller builds to pick up two conflicting Qt
copies, a common source of "could not find or load the Qt platform
plugin" crashes in packaged Windows exes. The headless package avoids
that class of bug entirely.

## Using the app

1. **Open** an image (or drag-and-drop it onto the left pane), or use a
   **Preset** for common cases (Clean Scan, Phone Photo, Faint Ink, Bold
   Signature, Maximum Clean).
2. **Auto Clean** estimates starting parameters from the image
   automatically.
3. Compare **ORIGINAL** vs **RESULT** side by side; the status bar shows
   a confidence estimate and any warnings (e.g. "perspective correction
   skipped — confidence too low," "very little ink detected").
4. Toggle **Transparent PNG** to preview against a checkerboard.
5. **Export PNG/JPG** — JPG exports automatically flatten transparency to
   a white background (with a heads-up dialog).
6. **Batch…** processes a folder of images with a progress dialog and a
   final success/failure summary; individual file failures don't stop
   the batch.

## Privacy / offline guarantee

- No network calls anywhere in `src/` or `ui/`.
- No analytics, telemetry, or crash reporting.
- No account or login.
- Source images are never copied, uploaded, or cached outside the
  in-memory working copy used during processing.
