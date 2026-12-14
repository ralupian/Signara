"""
Background workers.

V4 ran extract_signature() directly on the GUI thread from every slider
change, load, and batch iteration -- with QApplication.processEvents()
sprinkled in during batch to avoid the window looking frozen. That's
fragile (a slow frame can still stall input) and doesn't provide real
cancellation. Here, single-image and batch processing both run on a
QThread; the GUI thread only ever receives finished results via signals.

Generation IDs (spec #32): the V5 rewrite avoided stale-result races by
disconnecting the previous worker's signals before starting a new one.
That works, but it's a side-channel invariant (it depends on exactly one
listener ever being connected) rather than an explicit protocol. This
version gives every ProcessWorker a `generation` id; the result/failure
signals carry that id back, and the caller (main_window) only applies a
result if it's still the newest generation it started -- so an in-flight
older worker can finish after a newer one and simply be ignored, per the
spec's "Request 41 / 42 / 43 -- only the newest may update the UI."

Cancellation (V6.2 fix): generation IDs alone only prevent a stale
result from reaching the UI -- they don't stop the superseded worker's
CPU work from continuing. A hostile-review audit correctly pointed out
that (a) rapid slider changes could pile up several full pipeline runs
computing in parallel for no benefit, and (b) closing the app while a
worker is mid-run only bounded how long the GUI *waited* via
`QThread.wait(timeout)`, not whether the thread's Python code kept
running past that timeout. Each ProcessWorker now owns a
`pipeline.CancellationToken`; `cancel()` sets it, and process_image()
itself checks it between pipeline stages (see pipeline.py) and raises
`ProcessingCancelled` to stop doing further work -- actual cooperative
cancellation, not just a result the caller agrees to ignore.
"""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal
from pathlib import Path
import numpy as np

from src import image_io, pipeline, perspective
from src.presets import PipelineParams


class ProcessWorker(QThread):
    """Runs the pipeline for a single already-loaded source image."""

    finished_ok = Signal(object, int)   # pipeline.ProcessingResult, generation
    failed = Signal(str, int)           # message, generation
    cancelled = Signal(int)             # generation

    def __init__(self, source_bgr, params: PipelineParams, generation: int, benchmark: bool = False, parent=None):
        super().__init__(parent)
        self._source = source_bgr
        self._params = params
        self.generation = generation
        self._benchmark = benchmark
        self._cancel_token = pipeline.CancellationToken()

    def cancel(self):
        """Request cooperative cancellation -- see module docstring."""
        self._cancel_token.cancel()

    def run(self):
        try:
            result = pipeline.process_image(
                self._source, self._params, benchmark=self._benchmark, cancel_token=self._cancel_token,
            )
            self.finished_ok.emit(result, self.generation)
        except pipeline.ProcessingCancelled:
            self.cancelled.emit(self.generation)
        except Exception as exc:  # noqa: BLE001 -- surface any failure to the UI, never crash silently
            self.failed.emit(str(exc), self.generation)


class LoadWorker(QThread):
    """Loads + EXIF-normalizes an image off the GUI thread."""

    finished_ok = Signal(object, str, object, int)   # image, filename, dpi (tuple or None), generation
    failed = Signal(str, int)

    def __init__(self, path: str, generation: int, parent=None):
        super().__init__(parent)
        self._path = path
        self.generation = generation

    def run(self):
        try:
            img = image_io.load_image_bgr(self._path)
            dpi = image_io.read_dpi(self._path)
            self.finished_ok.emit(img, Path(self._path).name, dpi, self.generation)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc), self.generation)


class BatchWorker(QThread):
    """
    Processes a list of files to an output folder, reporting progress and
    continuing past individual failures (spec #37: batch must not abort
    on the first error, and must report per-file success/failure).

    Emits per-file status transitions (spec #37's ✓/●/○/✕ list) plus a
    small thumbnail on success, so the UI can show a live status list
    instead of just an aggregate progress bar.
    """

    file_started = Signal(int, str)                       # index, filename
    file_succeeded = Signal(int, str, str, object)         # index, filename, out_path, thumbnail_bgr
    file_failed = Signal(int, str, str)                    # index, filename, error message
    file_cancelled = Signal(int, str)                      # index, filename -- never started (V6.2)
    progress = Signal(int, int)                            # done, total
    finished_all = Signal(int, int, int)                   # success_count, failure_count, cancelled_count

    def __init__(
        self,
        paths: list[str],
        out_folder: str,
        params: PipelineParams,
        output_suffix: str = "_cleaned",
        output_format: str = "png",
        parent=None,
    ):
        super().__init__(parent)
        self._paths = paths
        self._out_folder = out_folder
        self._params = params
        self._output_suffix = output_suffix or "_cleaned"
        self._output_format = output_format if output_format in ("png", "jpg") else "png"
        self._cancelled = False

    def cancel(self):
        """Cancel after the current image finishes (spec #33: never corrupt state mid-file)."""
        self._cancelled = True

    def run(self):
        import cv2

        success = 0
        failure = 0
        total = len(self._paths)
        out_dir = Path(self._out_folder)

        for i, path in enumerate(self._paths):
            if self._cancelled:
                break
            name = Path(path).name
            self.file_started.emit(i, name)
            try:
                img = image_io.load_image_bgr(path)
                # JPG can't store alpha -- force an opaque render for
                # this file's params rather than let cv2/PIL flatten it
                # unpredictably later (spec #30's JPG-forces-white rule,
                # now honored in batch too, not just single-image export).
                file_params = self._params
                if self._output_format == "jpg" and file_params.transparent:
                    import dataclasses
                    file_params = dataclasses.replace(file_params, transparent=False)
                result = pipeline.process_image(img, file_params)
                ext = "jpg" if self._output_format == "jpg" else "png"
                out_path = out_dir / f"{Path(path).stem}{self._output_suffix}.{ext}"
                image_io.save_image(out_path, result.image)
                # Thumbnail must be composited onto white first when the
                # result is BGRA: slicing off the alpha channel directly
                # would show a solid block of the ink color (transparent
                # areas still hold the ink RGB value under an alpha of 0
                # in _composite()'s BGRA branch), not the signature shape.
                if result.image.ndim == 3 and result.image.shape[2] == 4:
                    a = result.image[:, :, 3:4].astype(np.float32) / 255.0
                    rgb = result.image[:, :, :3].astype(np.float32)
                    white = np.full_like(rgb, 255.0)
                    thumb_source = (rgb * a + white * (1 - a)).astype(np.uint8)
                else:
                    thumb_source = result.image[:, :, :3]
                thumb = cv2.resize(thumb_source, (96, 96), interpolation=cv2.INTER_AREA)
                success += 1
                self.file_succeeded.emit(i, name, str(out_path), thumb)
            except Exception as exc:  # noqa: BLE001 -- one bad file must not stop the batch
                failure += 1
                self.file_failed.emit(i, name, str(exc))
            self.progress.emit(i + 1, total)

        # V6.2 fix: cancelling mid-batch previously left not-yet-started
        # files' status untouched (still "Waiting") and reported them as
        # neither succeeded nor failed -- e.g. "3 succeeded, 0 failed"
        # after cancelling 7 of 10, silently dropping what happened to
        # the other 7. Explicitly mark and count every file that never
        # got a chance to start.
        cancelled = 0
        processed_count = success + failure
        if self._cancelled:
            for j in range(processed_count, total):
                cancelled += 1
                self.file_cancelled.emit(j, Path(self._paths[j]).name)
            self.progress.emit(processed_count, total)

        self.finished_all.emit(success, failure, cancelled)
