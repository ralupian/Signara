from __future__ import annotations

import cv2
import numpy as np
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QPointF, QUrl
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QShortcut, QKeySequence, QPalette, QIcon, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QSlider, QVBoxLayout,
    QHBoxLayout, QFileDialog, QMessageBox, QGroupBox, QCheckBox, QComboBox,
    QSizePolicy, QDialog, QScrollArea, QLineEdit, QDialogButtonBox,
    QListWidget, QListWidgetItem, QTextEdit,
)

from src import image_io, pipeline
from src.presets import PRESETS, PRESET_SUBTITLES, DEFAULT_PRESET, PipelineParams, recommend_preset
from src.thicken import StrokeStrength
from src.version import APP_NAME, __version__
from .worker import ProcessWorker, LoadWorker, BatchWorker

INK_APPEARANCE_LABELS = ["Pure Black", "Natural Ink Color"]
_INK_APPEARANCE_TO_VALUE = {"Pure Black": "black", "Natural Ink Color": "natural"}
_VALUE_TO_INK_APPEARANCE = {v: k for k, v in _INK_APPEARANCE_TO_VALUE.items()}

THEMES = ["System", "Light", "Dark"]

CHECKER_BG = "#ffffff"


def _app_resource_path(*parts: str) -> Path:
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    else:
        base = Path(__file__).resolve().parents[1]
    return base.joinpath(*parts)


def _checkerboard_pixmap(size, cell=12):
    """A light checkerboard so transparent-background results are visible against the preview pane."""
    w, h = size
    img = QImage(w, h, QImage.Format_RGB32)
    painter = QPainter(img)
    light, dark = QColor(255, 255, 255), QColor(225, 225, 225)
    for y in range(0, h, cell):
        for x in range(0, w, cell):
            color = dark if ((x // cell) + (y // cell)) % 2 == 0 else light
            painter.fillRect(x, y, cell, cell, color)
    painter.end()
    return QPixmap.fromImage(img)


def render_to_label(widget: QLabel, img: np.ndarray | None):
    if img is None:
        return
    if img.ndim == 3 and img.shape[2] == 4:
        # Composite BGRA over a checkerboard so transparency is visible,
        # instead of V4's crude "any alpha -> black" preview.
        target = widget.size()
        base = _checkerboard_pixmap((max(1, target.width()), max(1, target.height())))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        h, w = rgb.shape[:2]
        q = QImage(rgb.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
        pm = QPixmap.fromImage(q).scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        canvas = QPixmap(base.size())
        painter = QPainter(canvas)
        painter.drawPixmap(0, 0, base)
        x = (base.width() - pm.width()) // 2
        y = (base.height() - pm.height()) // 2
        painter.drawPixmap(x, y, pm)
        painter.end()
        widget.setPixmap(canvas)
        return

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, c = rgb.shape
    q = QImage(rgb.data, w, h, c * w, QImage.Format_RGB888).copy()
    widget.setPixmap(QPixmap.fromImage(q).scaled(widget.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


def to_qpixmap(img: np.ndarray) -> QPixmap:
    """Convert a BGR or BGRA uint8 array to a QPixmap with no baked-in background."""
    if img.ndim == 3 and img.shape[2] == 4:
        rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        h, w = rgba.shape[:2]
        q = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, c = rgb.shape
        q = QImage(rgb.data, w, h, c * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(q)


class DropLabel(QLabel):
    def __init__(self, owner):
        super().__init__("Drop an image here\nor click Open")
        self.owner = owner
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("border:2px dashed #888;border-radius:14px;padding:20px;color:#666;")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.owner.load_image(event.mimeData().urls()[0].toLocalFile())


class CompareWidget(QWidget):
    """
    Before/after wipe comparison (spec #26), Original/Result quick
    toggle (spec #27), and Fit/100%/200%/400% zoom (spec #28).

    Both images are scaled-to-fit independently into the same widget
    rect rather than pixel-registered: once cropping/perspective
    correction changes the result's framing relative to the original,
    there is no true shared pixel coordinate space between "before" and
    "after" -- this is an inherent property of the feature, not a
    shortcut. The wipe still gives an effective side-by-side "how much
    cleaner is this" comparison, which is what the feature is for.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.original_pixmap: QPixmap | None = None
        self.result_pixmap: QPixmap | None = None
        self.split = 0.5
        self.show_result_only = False
        self.show_original_only = False
        self.zoom_mode = "Fit"
        self.bg_mode = "Checkerboard"
        self._dragging = False
        self.setMinimumSize(420, 320)
        self.setMouseTracking(True)
        self.setStyleSheet("border:2px solid #ccc;border-radius:14px;")
        self.setFocusPolicy(Qt.StrongFocus)

    def set_images(self, original_bgr: np.ndarray | None, result_bgr: np.ndarray | None):
        self.original_pixmap = to_qpixmap(original_bgr) if original_bgr is not None else None
        self.result_pixmap = to_qpixmap(result_bgr) if result_bgr is not None else None
        self.update()

    def toggle_result_only(self):
        """Space (spec #27): quickly flip between Original and Result."""
        self.show_result_only = not self.show_result_only
        self.show_original_only = False
        self.update()

    def set_zoom(self, mode: str):
        self.zoom_mode = mode
        self.update()

    def set_bg_mode(self, mode: str):
        self.bg_mode = mode
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.original_pixmap and self.result_pixmap:
            self._dragging = True
            self._update_split(event.position().x())

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._update_split(event.position().x())

    def mouseReleaseEvent(self, event):
        self._dragging = False

    def _update_split(self, x: float):
        self.split = float(np.clip(x / max(1, self.width()), 0.0, 1.0))
        self.update()

    def _fitted(self, pm: QPixmap, rect):
        if pm is None or pm.isNull():
            return None, 0, 0
        if self.zoom_mode == "Fit":
            scaled = pm.scaled(rect.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        else:
            factor = {"100%": 1.0, "200%": 2.0, "400%": 4.0}.get(self.zoom_mode, 1.0)
            target = pm.size() * factor
            scaled = pm.scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        x = (rect.width() - scaled.width()) // 2
        y = (rect.height() - scaled.height()) // 2
        return scaled, x, y

    def paintEvent(self, event):
        painter = QPainter(self)
        rect = self.rect()

        if self.bg_mode == "Checkerboard":
            painter.drawPixmap(0, 0, _checkerboard_pixmap((max(1, rect.width()), max(1, rect.height()))))
        else:
            color = {
                "White": QColor(255, 255, 255), "Black": QColor(20, 20, 20), "Gray": QColor(160, 160, 160),
            }.get(self.bg_mode, QColor(255, 255, 255))
            painter.fillRect(rect, color)

        if self.original_pixmap is None and self.result_pixmap is None:
            painter.setPen(QColor(120, 120, 120))
            painter.drawText(rect, Qt.AlignCenter, "Drop an image here\nor click Open")
            painter.end()
            return

        if self.show_result_only and self.result_pixmap is not None:
            pm, x, y = self._fitted(self.result_pixmap, rect)
            if pm is not None:
                painter.drawPixmap(x, y, pm)
        elif self.result_pixmap is None or self.original_pixmap is None:
            pm, x, y = self._fitted(self.original_pixmap or self.result_pixmap, rect)
            if pm is not None:
                painter.drawPixmap(x, y, pm)
        else:
            opm, ox, oy = self._fitted(self.original_pixmap, rect)
            rpm, rx, ry = self._fitted(self.result_pixmap, rect)
            divider_x = int(rect.width() * self.split)
            if opm is not None:
                painter.save()
                painter.setClipRect(0, 0, divider_x, rect.height())
                painter.drawPixmap(ox, oy, opm)
                painter.restore()
            if rpm is not None:
                painter.save()
                painter.setClipRect(divider_x, 0, rect.width() - divider_x, rect.height())
                painter.drawPixmap(rx, ry, rpm)
                painter.restore()
            painter.setPen(QColor(255, 255, 255))
            painter.drawLine(divider_x, 0, divider_x, rect.height())
            painter.setPen(QColor(50, 50, 50))
            painter.drawLine(divider_x - 1, 0, divider_x - 1, rect.height())
            handle_y = rect.height() // 2
            painter.setBrush(QColor(255, 255, 255))
            painter.drawEllipse(QPointF(divider_x, handle_y), 9, 9)
        painter.end()


class CompareDialog(QDialog):
    """
    Dedicated before/after wipe view (spec #25/#26/#27/#28/#29). Kept as
    a focused dialog rather than replacing the main window's side-by-side
    panes, so both UX patterns the spec calls out (persistent side-by-side
    ORIGINAL/RESULT, and an on-demand wipe comparison) are available.
    """

    def __init__(self, original_bgr, result_bgr, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Compare — drag to wipe, Space to toggle")
        self.resize(1000, 720)
        layout = QVBoxLayout(self)

        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Zoom"))
        self.zoom_combo = QComboBox()
        self.zoom_combo.addItems(["Fit", "100%", "200%", "400%"])
        self.zoom_combo.currentTextChanged.connect(self._on_zoom_changed)
        toolbar.addWidget(self.zoom_combo)

        toolbar.addWidget(QLabel("Preview background"))
        self.bg_combo = QComboBox()
        self.bg_combo.addItems(["Checkerboard", "White", "Black", "Gray"])
        self.bg_combo.currentTextChanged.connect(self._on_bg_changed)
        toolbar.addWidget(self.bg_combo)

        toolbar.addStretch()
        hint = QLabel("Drag the divider to wipe  •  Space: toggle Original/Result  •  +/-: zoom  •  0: fit  •  1: 100%")
        hint.setStyleSheet("color:#666;")
        toolbar.addWidget(hint)
        layout.addLayout(toolbar)

        self.compare = CompareWidget()
        self.compare.set_images(original_bgr, result_bgr)
        layout.addWidget(self.compare, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

        for seq, fn in [
            ("Space", self.compare.toggle_result_only),
            ("+", lambda: self._step_zoom(1)),
            ("=", lambda: self._step_zoom(1)),
            ("-", lambda: self._step_zoom(-1)),
            ("0", lambda: self.zoom_combo.setCurrentText("Fit")),
            ("1", lambda: self.zoom_combo.setCurrentText("100%")),
        ]:
            sc = QShortcut(QKeySequence(seq), self)
            sc.activated.connect(fn)

    def _on_zoom_changed(self, mode: str):
        self.compare.set_zoom(mode)

    def _on_bg_changed(self, mode: str):
        self.compare.set_bg_mode(mode)

    def _step_zoom(self, direction: int):
        levels = ["Fit", "100%", "200%", "400%"]
        idx = levels.index(self.zoom_combo.currentText())
        idx = max(0, min(len(levels) - 1, idx + direction))
        self.zoom_combo.setCurrentText(levels[idx])


class ExportDialog(QDialog):
    """
    Export panel (spec #30): Format / Background / Resolution / Ink /
    Filename. Re-runs the pipeline with export-specific overrides on top
    of the current on-screen settings (crop/sensitivity/etc. stay as
    configured in the main window) rather than mutating the live preview
    state, so opening this dialog and cancelling never changes what's
    shown behind it.

    Canvas (Tight/Normal/Loose/Custom) from the full spec is not
    implemented here -- only the existing Tight-crop toggle/padding
    slider on the main window apply; see CHANGELOG "What was NOT done".
    """

    def __init__(self, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.setWindowTitle("Export")
        self.resize(420, 360)
        layout = QVBoxLayout(self)

        def _row(label_text, widget):
            row = QHBoxLayout()
            row.addWidget(QLabel(label_text))
            row.addStretch()
            row.addWidget(widget)
            layout.addLayout(row)

        self.format_combo = QComboBox()
        self.format_combo.addItems(["PNG", "JPG", "SVG"])
        _row("Format", self.format_combo)

        self.background_combo = QComboBox()
        self.background_combo.addItems(["Transparent", "White"])
        self.background_combo.setCurrentText(
            "Transparent" if main_window.transparent.isChecked() else "White"
        )
        _row("Background", self.background_combo)

        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems(["Original", "2×", "3×", "4×"])
        self.resolution_combo.setCurrentIndex(main_window.scale.currentIndex())
        _row("Resolution", self.resolution_combo)

        self.ink_combo = QComboBox()
        self.ink_combo.addItems(INK_APPEARANCE_LABELS)
        self.ink_combo.setCurrentText(main_window.ink_appearance_combo.currentText())
        _row("Ink", self.ink_combo)

        self.filename_edit = QLineEdit("signature_cleaned.png")
        _row("Filename", self.filename_edit)

        self.preserve_dpi_check = QCheckBox("Preserve original DPI")
        has_dpi = main_window.source_dpi is not None
        self.preserve_dpi_check.setEnabled(has_dpi)
        self.preserve_dpi_check.setChecked(has_dpi)
        self.preserve_dpi_check.setToolTip(
            "Source image DPI: {}".format(
                f"{main_window.source_dpi[0]:.0f}" if has_dpi else "not present in source file"
            )
        )
        layout.addWidget(self.preserve_dpi_check)

        self.format_combo.currentTextChanged.connect(self._sync_filename_ext)
        self.format_combo.currentTextChanged.connect(self._on_format_changed)

        note = QLabel(
            "JPG cannot store transparency -- the background will be forced to white for JPG exports."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#666;")
        layout.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._do_export)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_format_changed(self, fmt: str):
        if fmt == "JPG":
            self.background_combo.setCurrentText("White")
            self.background_combo.setEnabled(False)
            self.resolution_combo.setEnabled(True)
        elif fmt == "SVG":
            # SVG is inherently vector/resolution-independent and has no
            # JPG-style alpha limitation, so background/resolution don't
            # apply the same way -- disable rather than show controls
            # that would silently do nothing.
            self.background_combo.setEnabled(False)
            self.resolution_combo.setEnabled(False)
        else:
            self.background_combo.setEnabled(True)
            self.resolution_combo.setEnabled(True)

    def _sync_filename_ext(self, fmt: str):
        ext = {"JPG": ".jpg", "SVG": ".svg"}.get(fmt, ".png")
        stem = Path(self.filename_edit.text()).stem or "signature_cleaned"
        self.filename_edit.setText(stem + ext)

    def _do_export(self):
        if self.main_window.source is None:
            QMessageBox.information(self, "Nothing to export", "Open and process an image first.")
            return
        fmt = self.format_combo.currentText()
        default_name = self.filename_edit.text().strip() or "signature_cleaned.png"
        filt = {"PNG": "PNG (*.png)", "JPG": "JPG (*.jpg)", "SVG": "SVG (*.svg)"}[fmt]
        p, _ = QFileDialog.getSaveFileName(self, "Export signature", default_name, filt)
        if not p:
            return
        try:
            params = self.main_window._current_params()
            params.ink_appearance = _INK_APPEARANCE_TO_VALUE.get(self.ink_combo.currentText(), "black")

            if fmt == "SVG":
                svg_result = pipeline.process_image_svg(self.main_window.source, params)
                Path(p).write_text(svg_result.svg, encoding="utf-8")
                if svg_result.warnings:
                    QMessageBox.information(self, "SVG exported", "\n".join(svg_result.warnings))
            else:
                params.transparent = self.background_combo.currentText() == "Transparent" and fmt == "PNG"
                params.output_scale = self.resolution_combo.currentIndex() + 1
                result = pipeline.process_image(self.main_window.source, params)
                dpi = self.main_window.source_dpi if self.preserve_dpi_check.isChecked() else None
                image_io.save_image(p, result.image, dpi=dpi)
            self.main_window.status.setText(f"Saved {Path(p).name}")
            self.accept()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export failed", str(exc))


class AboutDialog(QDialog):
    """
    About + Privacy Center (spec #41/#46). The checklist below is a
    genuine architectural claim, not marketing copy -- there is no
    networking-capable import (requests/urllib/socket/http.client/etc.)
    anywhere in this codebase; this was grepped and confirmed as part of
    this dialog's own review, not assumed.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.resize(440, 420)
        layout = QVBoxLayout(self)

        title = QLabel(APP_NAME)
        title.setStyleSheet("font-size:20px;font-weight:700;")
        layout.addWidget(title)
        layout.addWidget(QLabel(f"Version {__version__}"))

        layout.addWidget(QLabel("Privacy / Offline"))
        checklist = QTextEdit()
        checklist.setReadOnly(True)
        checklist.setPlainText(
            "\u2713 Images stay on this computer\n"
            "\u2713 No cloud processing\n"
            "\u2713 No uploads\n"
            "\u2713 No account required\n"
            "\u2713 No telemetry or analytics\n"
            "\u2713 No runtime internet access required\n"
            "\u2713 Exported files never carry the original photo's camera/GPS/timestamp "
            "metadata -- only DPI is optionally written, if you choose to preserve it, "
            "for print-size accuracy\n\n"
            "This application has no networking-capable import anywhere in its source "
            "(no requests/urllib/socket/http client libraries) -- it is not technically "
            "capable of sending your images anywhere, regardless of settings."
        )
        layout.addWidget(checklist, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class BatchDialog(QDialog):
    """
    Batch processing UI (spec #37-#39): a live per-file status list with
    thumbnails, a preset applied to the whole batch, a configurable
    output-filename suffix, success/failure counts, cancel, retry
    failed, and a shortcut to open the output folder.
    """

    STATUS_ICON = {"waiting": "\u25cb", "processing": "\u25cf", "done": "\u2713", "failed": "\u2715", "cancelled": "\u25cb"}

    def __init__(self, paths: list[str], out_folder: str, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.out_folder = out_folder
        self.paths = paths
        self._worker: BatchWorker | None = None
        self.setWindowTitle("Batch processing")
        self.resize(560, 520)
        layout = QVBoxLayout(self)

        config_row = QHBoxLayout()
        config_row.addWidget(QLabel("Preset for this batch"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(PRESETS.keys()))
        self.preset_combo.setCurrentText(main_window.preset_combo.currentText()
                                          if main_window.preset_combo.currentText() in PRESETS
                                          else DEFAULT_PRESET)
        config_row.addWidget(self.preset_combo)
        config_row.addWidget(QLabel("Format"))
        self.format_combo = QComboBox()
        self.format_combo.addItems(["PNG", "JPG"])
        config_row.addWidget(self.format_combo)
        config_row.addWidget(QLabel("Output suffix"))
        self.suffix_edit = QLineEdit("_cleaned")
        self.suffix_edit.setMaximumWidth(140)
        self.suffix_edit.setToolTip("e.g. _cleaned, _signature, _transparent")
        config_row.addWidget(self.suffix_edit)
        layout.addLayout(config_row)

        self.list_widget = QListWidget()
        for p in paths:
            item = QListWidgetItem(f"{self.STATUS_ICON['waiting']}  {Path(p).name}  —  Waiting")
            self.list_widget.addItem(item)
        layout.addWidget(self.list_widget, 1)

        self.summary_label = QLabel(f"0 / {len(paths)} processed")
        layout.addWidget(self.summary_label)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Process All")
        self.start_btn.clicked.connect(self._start)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)
        self.retry_btn = QPushButton("Retry Failed")
        self.retry_btn.setEnabled(False)
        self.retry_btn.clicked.connect(self._retry_failed)
        self.open_folder_btn = QPushButton("Open Output Folder")
        self.open_folder_btn.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.out_folder))
        )
        for b in (self.start_btn, self.cancel_btn, self.retry_btn, self.open_folder_btn):
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        self._failed_paths: list[str] = []

    def _row_text(self, name: str, status: str, extra: str = "") -> str:
        return f"{self.STATUS_ICON[status]}  {name}  —  {status.title()}{('  ' + extra) if extra else ''}"

    def _start(self):
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.retry_btn.setEnabled(False)
        self._failed_paths = []
        params = PRESETS.get(self.preset_combo.currentText(), PRESETS[DEFAULT_PRESET])
        output_format = "jpg" if self.format_combo.currentText() == "JPG" else "png"
        self._worker = BatchWorker(
            self.paths, self.out_folder, params, self.suffix_edit.text(), output_format,
        )
        self._worker.file_started.connect(self._on_file_started)
        self._worker.file_succeeded.connect(self._on_file_succeeded)
        self._worker.file_failed.connect(self._on_file_failed)
        self._worker.file_cancelled.connect(self._on_file_cancelled)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_all.connect(self._on_finished)
        self._worker.start()

    def _cancel(self):
        if self._worker is not None:
            self._worker.cancel()
        self.cancel_btn.setEnabled(False)

    def _retry_failed(self):
        if not self._failed_paths:
            return
        dlg = BatchDialog(self._failed_paths, self.out_folder, self.main_window, self.parent())
        dlg.preset_combo.setCurrentText(self.preset_combo.currentText())
        dlg.format_combo.setCurrentText(self.format_combo.currentText())
        dlg.suffix_edit.setText(self.suffix_edit.text())
        dlg.exec()

    def _on_file_started(self, index: int, name: str):
        self.list_widget.item(index).setText(self._row_text(name, "processing"))

    def _on_file_succeeded(self, index: int, name: str, out_path: str, thumbnail_bgr):
        item = self.list_widget.item(index)
        item.setText(self._row_text(name, "done"))
        try:
            item.setIcon(QIcon(to_qpixmap(thumbnail_bgr)))
        except Exception:  # noqa: BLE001 -- thumbnail is cosmetic only
            pass

    def _on_file_failed(self, index: int, name: str, error: str):
        self.list_widget.item(index).setText(self._row_text(name, "failed", error[:60]))
        self._failed_paths.append(self.paths[index])

    def _on_file_cancelled(self, index: int, name: str):
        self.list_widget.item(index).setText(self._row_text(name, "cancelled", "never started"))

    def _on_progress(self, done: int, total: int):
        self.summary_label.setText(f"{done} / {total} processed")

    def _on_finished(self, success: int, failure: int, cancelled: int = 0):
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.retry_btn.setEnabled(bool(self._failed_paths))
        summary = f"Done — {success} succeeded, {failure} failed"
        if cancelled:
            summary += f", {cancelled} cancelled"
        self.summary_label.setText(summary)

    def closeEvent(self, event):
        """Safe shutdown (V6.1 fix, same reasoning as MainWindow.closeEvent):
        closing this dialog mid-batch must not leave a QThread running
        past its Python object's lifetime."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(5000)
        super().closeEvent(event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {__version__} — Offline")
        self.resize(1280, 900)
        # Sensible minimum window size (spec #46) -- below this the
        # control rows start clipping/overlapping.
        self.setMinimumSize(960, 700)
        icon_path = _app_resource_path("assets", "icon.ico")
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.source: np.ndarray | None = None
        self.source_path: str | None = None
        self.source_dpi: tuple[float, float] | None = None
        self.result: np.ndarray | None = None
        self._load_worker: LoadWorker | None = None
        self._process_worker: ProcessWorker | None = None
        # Generation counter for stale-result protection (spec #32) --
        # see ui/worker.py docstring. Every dispatched ProcessWorker
        # carries the generation that was current when it was started;
        # results tagged with an older generation than the one we're
        # currently waiting on are dropped rather than applied.
        self._generation = 0

        # Debounce: slider drags fire many valueChanged events; only
        # kick off a (thread-backed) reprocess after the user pauses.
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(180)
        self._debounce.timeout.connect(self._run_pipeline)

        root = QWidget()
        main = QVBoxLayout(root)

        title = QLabel("Signara")
        title.setStyleSheet("font-size:28px;font-weight:700;")
        main.addWidget(title)
        main.addWidget(QLabel("High-quality signature cleanup • 100% local • no server, account, or internet connection required"))

        panes = QHBoxLayout()
        left_col, right_col = QVBoxLayout(), QVBoxLayout()
        self.original = DropLabel(self)
        self.preview = QLabel("Clean result")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        for w in (self.original, self.preview):
            w.setMinimumSize(480, 360)
            w.setStyleSheet(w.styleSheet() + "border:2px solid #ccc;border-radius:14px;")
        left_col.addWidget(QLabel("ORIGINAL"))
        left_col.addWidget(self.original)
        right_col.addWidget(QLabel("RESULT"))
        right_col.addWidget(self.preview)
        panes.addLayout(left_col)
        panes.addLayout(right_col)
        main.addLayout(panes)

        # --- Presets -------------------------------------------------
        # Presets are a primary UX feature (spec #19/#22), not a
        # buried dropdown: a row of named, self-describing buttons is
        # the visible control; the QComboBox still exists (hidden) as
        # the single source of truth so the rest of the state-management
        # code (_on_preset_changed, "Custom" detection, etc.) is unchanged.
        preset_row = QHBoxLayout()
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(PRESETS.keys()) + ["Custom"])
        self.preset_combo.setCurrentText(DEFAULT_PRESET)
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)
        self.preset_combo.currentTextChanged.connect(self._sync_preset_buttons)
        self.preset_combo.hide()

        preset_scroll = QScrollArea()
        preset_scroll.setWidgetResizable(True)
        preset_scroll.setFixedHeight(78)
        preset_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        preset_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        preset_bar = QWidget()
        preset_bar_layout = QHBoxLayout(preset_bar)
        preset_bar_layout.setContentsMargins(2, 2, 2, 2)
        self.preset_buttons: dict[str, QPushButton] = {}
        for name in list(PRESETS.keys()) + ["Custom"]:
            subtitle = PRESET_SUBTITLES.get(name, "Manual control")
            btn = QPushButton(f"{name}\n{subtitle}")
            btn.setCheckable(True)
            btn.setMinimumWidth(140)
            btn.setStyleSheet(
                "QPushButton{padding:6px;text-align:left;border:1px solid #bbb;border-radius:10px;}"
                "QPushButton:checked{border:2px solid #2a6df4;background:#eaf1ff;font-weight:600;}"
            )
            btn.clicked.connect(lambda _checked, n=name: self.preset_combo.setCurrentText(n))
            self.preset_buttons[name] = btn
            preset_bar_layout.addWidget(btn)
        preset_bar_layout.addStretch()
        preset_scroll.setWidget(preset_bar)
        preset_row.addWidget(preset_scroll, 1)

        preset_side = QVBoxLayout()
        auto_btn = QPushButton("Auto Clean")
        auto_btn.setToolTip("Automatically estimate settings from the image, then process.")
        auto_btn.clicked.connect(self.auto_clean)
        preset_side.addWidget(auto_btn)
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(THEMES)
        self.theme_combo.currentTextChanged.connect(self._apply_theme)
        preset_side.addWidget(self.theme_combo)
        preset_row.addLayout(preset_side)
        main.addLayout(preset_row)

        # Smart Preset Selection (spec #20/#47): a short explanation of
        # what Auto Analyze detected and why it picked a given preset,
        # shown next to the preset row rather than buried in a tooltip.
        self.recommendation_label = QLabel("")
        self.recommendation_label.setStyleSheet("color:#555;font-style:italic;")
        self.recommendation_label.setWordWrap(True)
        main.addWidget(self.recommendation_label)

        # --- Controls --------------------------------------------------
        controls = QGroupBox("Quality controls")
        row = QHBoxLayout(controls)

        self.sensitivity = self._slider(80, 220, 150)
        self.noise = self._slider(0, 5, 1)
        self.padding = self._slider(0, 80, 32)

        self.strength_combo = QComboBox()
        self.strength_combo.addItems([s.name.title() for s in StrokeStrength])
        self.strength_combo.setCurrentIndex(StrokeStrength.MEDIUM)

        self.ink_appearance_combo = QComboBox()
        self.ink_appearance_combo.addItems(INK_APPEARANCE_LABELS)
        self.ink_appearance_combo.setToolTip(
            "Pure Black: clean near-black ink, regardless of original color.\n"
            "Natural Ink Color: preserve the signature's own color (blue pen, pencil, ...)."
        )

        for name, widget in [
            ("Ink sensitivity", self.sensitivity),
            ("Stroke strength", self.strength_combo),
            ("Noise removal", self.noise),
            ("Crop padding", self.padding),
            ("Ink appearance", self.ink_appearance_combo),
        ]:
            col = QVBoxLayout()
            col.addWidget(QLabel(name))
            col.addWidget(widget)
            row.addLayout(col)
        main.addWidget(controls)

        options = QHBoxLayout()
        self.perspective = QCheckBox("Perspective correction (auto-skips if uncertain)")
        self.perspective.setChecked(True)
        self.crop = QCheckBox("Tight crop")
        self.crop.setChecked(True)
        self.transparent = QCheckBox("Transparent PNG")
        self.scale = QComboBox()
        self.scale.addItems(["1×", "2×", "3×", "4×"])
        for q in (self.perspective, self.crop, self.transparent):
            q.stateChanged.connect(self._mark_custom_and_process)
            options.addWidget(q)
        self.scale.currentIndexChanged.connect(self._mark_custom_and_process)
        options.addWidget(QLabel("Output resolution"))
        options.addWidget(self.scale)
        options.addStretch()
        main.addLayout(options)

        buttons = QHBoxLayout()
        for text, fn in [
            ("Open", self.open_dialog), ("Batch…", self.batch),
            ("Compare", self.open_compare), ("Export…", self.open_export_dialog),
            ("Quick Export", self.quick_export), ("Benchmark", self.run_benchmark),
            ("Reset Settings", self.reset_settings), ("Reset", self.reset),
            ("About / Privacy", self.open_about),
        ]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            buttons.addWidget(b)
        main.addLayout(buttons)

        self.status = QLabel("Ready — processing stays on this PC. No network access is used or required.")
        self.status.setWordWrap(True)
        main.addWidget(self.status)

        self.sensitivity.valueChanged.connect(self._mark_custom_and_process)
        self.strength_combo.currentIndexChanged.connect(self._mark_custom_and_process)
        self.noise.valueChanged.connect(self._mark_custom_and_process)
        self.padding.valueChanged.connect(self._mark_custom_and_process)
        self.ink_appearance_combo.currentIndexChanged.connect(self._mark_custom_and_process)

        self.setCentralWidget(root)
        self._applying_preset = False
        self._on_preset_changed(DEFAULT_PRESET)
        self._sync_preset_buttons(DEFAULT_PRESET)

        # Keyboard shortcuts (spec #44). Undo/Redo are intentionally not
        # bound here -- there is no settings-history stack implemented
        # yet (see CHANGELOG "What was NOT done"), and binding a shortcut
        # to a no-op would be misleading.
        for seq, fn in [
            ("Ctrl+O", self.open_dialog),
            ("Ctrl+S", self.quick_export),
            ("Ctrl+Shift+S", self.open_export_dialog),
            ("Ctrl+B", self.batch),
            ("R", self.reset_settings),
        ]:
            sc = QShortcut(QKeySequence(seq), self)
            sc.activated.connect(fn)

    # ---------------------------------------------------------------- UI helpers
    def _slider(self, a, b, v):
        s = QSlider(Qt.Horizontal)
        s.setRange(a, b)
        s.setValue(v)
        return s

    def _mark_custom_and_process(self, *_args):
        if not self._applying_preset:
            block = self.preset_combo.blockSignals(True)
            self.preset_combo.setCurrentText("Custom")
            self.preset_combo.blockSignals(block)
            self._sync_preset_buttons("Custom")
        self._debounce.start()

    def _sync_preset_buttons(self, name: str):
        for preset_name, btn in self.preset_buttons.items():
            block = btn.blockSignals(True)
            btn.setChecked(preset_name == name)
            btn.blockSignals(block)

    def _apply_theme(self, theme: str):
        """System / Light / Dark (spec #45). A focused palette swap --
        not a full design-system pass (custom typography/spacing/icons
        per spec #45 are not implemented; see CHANGELOG)."""
        app = QApplication.instance()
        if app is None:
            return
        if theme == "System":
            app.setPalette(QApplication.style().standardPalette())
            return
        palette = QPalette()
        if theme == "Dark":
            palette.setColor(QPalette.Window, QColor(37, 37, 38))
            palette.setColor(QPalette.WindowText, QColor(230, 230, 230))
            palette.setColor(QPalette.Base, QColor(30, 30, 30))
            palette.setColor(QPalette.Text, QColor(230, 230, 230))
            palette.setColor(QPalette.Button, QColor(50, 50, 52))
            palette.setColor(QPalette.ButtonText, QColor(230, 230, 230))
        else:  # Light
            palette.setColor(QPalette.Window, QColor(245, 245, 245))
            palette.setColor(QPalette.WindowText, QColor(20, 20, 20))
            palette.setColor(QPalette.Base, QColor(255, 255, 255))
            palette.setColor(QPalette.Text, QColor(20, 20, 20))
            palette.setColor(QPalette.Button, QColor(235, 235, 235))
            palette.setColor(QPalette.ButtonText, QColor(20, 20, 20))
        app.setPalette(palette)

    def _on_preset_changed(self, name: str):
        if name == "Custom":
            return
        params = PRESETS.get(name)
        if params is None:
            return
        self._applying_preset = True
        self.sensitivity.setValue(params.sensitivity)
        self.strength_combo.setCurrentIndex(int(params.strength))
        self.noise.setValue(params.noise_removal)
        self.padding.setValue(params.padding)
        self.perspective.setChecked(params.apply_perspective)
        self.crop.setChecked(params.crop)
        self.transparent.setChecked(params.transparent)
        self.scale.setCurrentIndex(params.output_scale - 1)
        self.ink_appearance_combo.setCurrentText(
            _VALUE_TO_INK_APPEARANCE.get(params.ink_appearance, "Pure Black")
        )
        subtitle = PRESET_SUBTITLES.get(name, "")
        if subtitle:
            self.recommendation_label.setText(subtitle)
        self._applying_preset = False
        self._debounce.start()

    def _current_params(self) -> PipelineParams:
        return PipelineParams(
            sensitivity=self.sensitivity.value(),
            strength=StrokeStrength(self.strength_combo.currentIndex()),
            noise_removal=self.noise.value(),
            apply_perspective=self.perspective.isChecked(),
            crop=self.crop.isChecked(),
            padding=self.padding.value(),
            transparent=self.transparent.isChecked(),
            output_scale=self.scale.currentIndex() + 1,
            ink_appearance=_INK_APPEARANCE_TO_VALUE.get(
                self.ink_appearance_combo.currentText(), "black"
            ),
        )

    # ---------------------------------------------------------------- load / process
    def open_dialog(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Open signature", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)",
        )
        if p:
            self.load_image(p)

    def load_image(self, path: str):
        self.status.setText(f"Loading {Path(path).name}…")
        # Shares the same generation counter as _run_pipeline (spec #32
        # / V6.1 fix): opening image B before image A finishes loading
        # bumps the generation, so if A's LoadWorker returns after B's,
        # A's now-stale result is dropped instead of clobbering B on
        # screen -- the same "only the newest generation wins" rule
        # process_image results already followed, now applied to loads.
        self._generation += 1
        worker = LoadWorker(path, self._generation)
        worker.finished_ok.connect(self._on_loaded)
        worker.failed.connect(self._on_load_failed)
        worker.finished.connect(worker.deleteLater)
        self._load_worker = worker
        worker.start()

    def _on_loaded(self, img, name, dpi, generation):
        if generation != self._generation:
            return  # a newer Open/Reset superseded this load -- discard
        self.source = img
        self.source_path = name
        self.source_dpi = dpi
        render_to_label(self.original, self.source)
        self.status.setText(f"Loaded {name}")
        try:
            preset_name, reason = recommend_preset(img)
            self.recommendation_label.setText(f"Recommended: {preset_name} -- {reason}")
        except Exception:  # noqa: BLE001 -- recommendation is advisory, never block loading on it
            pass
        self._run_pipeline()

    def _on_load_failed(self, message: str, generation: int):
        if generation != self._generation:
            return  # stale failure from a superseded load -- discard
        QMessageBox.critical(self, "Couldn't open image", message)
        self.status.setText("Ready — processing stays on this PC.")

    def auto_clean(self):
        if self.source is None:
            QMessageBox.information(self, "No image", "Open an image first.")
            return
        params = pipeline.auto_params(self.source)
        self._applying_preset = True
        self.sensitivity.setValue(params.sensitivity)
        self.perspective.setChecked(params.apply_perspective)
        self._applying_preset = False
        block = self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentText("Custom")
        self.preset_combo.blockSignals(block)
        self._sync_preset_buttons("Custom")
        self._run_pipeline()

    def _run_pipeline(self):
        if self.source is None:
            return
        self.status.setText("Processing…")
        params = self._current_params()
        # Cancel-obsolete-processing (V6.2 fix): previously a superseded
        # worker was left to run to completion and simply had its result
        # ignored via the generation check below -- wasted CPU work,
        # worse on rapid slider drags or low-end PCs. Now the old worker
        # is asked to cooperatively cancel (see pipeline.CancellationToken)
        # before the new one starts.
        if self._process_worker is not None and self._process_worker.isRunning():
            self._process_worker.cancel()
        # Generation-ID race protection (spec #32): bump the generation
        # counter for every dispatched run. An older worker's signal is
        # still connected (so it's never a leaked/dangling connection),
        # but its result is ignored in _on_processed/_on_process_failed
        # if a newer generation has since been started -- an in-flight
        # older worker can never overwrite a newer result.
        self._generation += 1
        worker = ProcessWorker(self.source, params, self._generation)
        worker.finished_ok.connect(self._on_processed)
        worker.failed.connect(self._on_process_failed)
        worker.cancelled.connect(self._on_process_cancelled)
        worker.finished.connect(worker.deleteLater)
        self._process_worker = worker
        worker.start()

    def _on_processed(self, result: pipeline.ProcessingResult, generation: int):
        if generation != self._generation:
            return  # stale result from a superseded run -- discard
        self.result = result.image
        render_to_label(self.preview, self.result)
        parts = [f"Overall: {result.overall_label} ({result.overall_confidence:.0%})"]
        if result.quality:
            parts.append(
                "Detection {:.0%} • Background {:.0%} • Strokes {:.0%}".format(
                    result.quality.get("detection", 0.0),
                    result.quality.get("background_separation", 0.0),
                    result.quality.get("stroke_preservation", 0.0),
                )
            )
        if result.warnings:
            parts.append(" • ".join(result.warnings))
        self.status.setText("  |  ".join(parts))

    def _on_process_failed(self, message: str, generation: int):
        if generation != self._generation:
            return  # stale failure from a superseded run -- discard
        QMessageBox.critical(self, "Processing error", message)
        self.status.setText("Processing failed — see error dialog.")

    def _on_process_cancelled(self, generation: int):
        # Expected/routine (e.g. superseded by a newer slider change or
        # Reset) -- never shown as an error. Only worth a status update
        # if it's still the run the user is currently waiting on.
        if generation == self._generation:
            self.status.setText("Cancelled — starting a newer request…")

    # ---------------------------------------------------------------- compare / export
    def open_compare(self):
        if self.source is None or self.result is None:
            QMessageBox.information(self, "Nothing to compare", "Open and process an image first.")
            return
        dlg = CompareDialog(self.source, self.result, self)
        dlg.exec()

    def open_about(self):
        AboutDialog(self).exec()

    def run_benchmark(self):
        """
        Developer Benchmark Mode (spec #52): report input size + per-stage
        timings + total.

        V6.2 fix: this used to call pipeline.process_image() directly on
        the GUI thread -- fine for a small preview, but a large image
        would freeze the whole UI for the duration, exactly the kind of
        blocking call every OTHER processing path in this app already
        avoids via ProcessWorker. Reuses ProcessWorker (with
        benchmark=True) instead of a bespoke thread.
        """
        if self.source is None:
            QMessageBox.information(self, "No image", "Open an image first.")
            return
        params = self._current_params()
        self.status.setText("Running benchmark…")
        self._generation += 1
        worker = ProcessWorker(self.source, params, self._generation, benchmark=True)
        worker.finished_ok.connect(self._on_benchmark_result)
        worker.failed.connect(self._on_process_failed)
        worker.finished.connect(worker.deleteLater)
        self._process_worker = worker
        worker.start()

    def _on_benchmark_result(self, result: pipeline.ProcessingResult, generation: int):
        if generation != self._generation:
            return
        h, w = self.source.shape[:2]
        lines = [f"Input size: {w}x{h}", ""]
        for stage, ms in result.stage_timings_ms.items():
            if stage == "total":
                continue
            lines.append(f"{stage}: {ms:.1f} ms")
        lines.append("")
        lines.append(f"Total: {result.stage_timings_ms.get('total', 0.0):.1f} ms")
        lines.append("")
        lines.append(
            "Peak RAM is not measured -- doing so reliably would need an extra "
            "dependency (psutil), which the spec itself asks to avoid unless it "
            "earns its place. Not implemented; see CHANGELOG."
        )
        self.status.setText("Benchmark complete.")
        QMessageBox.information(self, "Benchmark", "\n".join(lines))

    def open_export_dialog(self):
        if self.result is None:
            QMessageBox.information(self, "Nothing to export", "Open and process an image first.")
            return
        dlg = ExportDialog(self, self)
        dlg.exec()

    def quick_export(self):
        """Ctrl+S: export immediately with the current on-screen settings (spec #44)."""
        if self.result is None:
            QMessageBox.information(self, "Nothing to export", "Open and process an image first.")
            return
        default_name = "signature_cleaned.png"
        p, selected_filter = QFileDialog.getSaveFileName(
            self, "Export signature", default_name, "PNG (*.png);;JPG (*.jpg)"
        )
        if not p:
            return
        try:
            if p.lower().endswith(".jpg") or p.lower().endswith(".jpeg"):
                if self.transparent.isChecked():
                    QMessageBox.information(
                        self, "JPG has no transparency",
                        "JPG cannot store transparency, so the background will be white in the exported file."
                    )
            image_io.save_image(p, self.result)
            self.status.setText(f"Saved {Path(p).name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export failed", str(exc))

    # ---------------------------------------------------------------- batch
    def batch(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select signatures", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)",
        )
        if not paths:
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose output folder")
        if not folder:
            return
        dlg = BatchDialog(paths, folder, self, self)
        dlg.exec()

    # ---------------------------------------------------------------- misc
    def reset_settings(self):
        """
        R shortcut / "Reset Settings" button (spec #43): reset the
        CONTROLS to the active preset's defaults (or Phone Photo if
        currently on Custom). Distinct from "Reset" below, which clears
        the loaded image entirely ("Revert Image").
        """
        name = self.preset_combo.currentText()
        if name == "Custom":
            name = DEFAULT_PRESET
        self._on_preset_changed(name)
        block = self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentText(name)
        self.preset_combo.blockSignals(block)
        self._sync_preset_buttons(name)

    def reset(self):
        # Invalidate any outstanding load/process worker BEFORE clearing
        # state (V6.1 fix): without this, a worker already in flight when
        # Reset is pressed can still finish afterward and, since it was
        # dispatched under a generation number that (without this bump)
        # would still match, repopulate self.source/self.result with the
        # old image/result as if Reset never happened.
        self._generation += 1
        self.source = None
        self.result = None
        self.original.clear()
        self.original.setText("Drop an image here\nor click Open")
        self.preview.clear()
        self.preview.setText("Clean result")
        self.recommendation_label.setText("")
        self.status.setText("Ready — processing stays on this PC.")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.source is not None:
            render_to_label(self.original, self.source)
        if self.result is not None:
            render_to_label(self.preview, self.result)

    def closeEvent(self, event):
        """
        Deterministic shutdown (V6.1 fix, cooperative-cancellation
        correction in V6.2): a hostile-review audit correctly pointed
        out that `worker.wait(timeout)` timing out does NOT stop the
        thread -- it only bounds how long the GUI waits, so the old
        version of this method could still exit while a ProcessWorker
        kept computing in the background. ProcessWorker now supports
        real cooperative cancellation (see pipeline.CancellationToken /
        ui/worker.py), so this calls cancel() first and gives the
        pipeline a chance to actually stop at its next checked stage
        boundary before the bounded wait() -- LoadWorker has no such
        token (a single image load is not staged the way processing is,
        and is already short), so it's still just waited on directly.
        """
        self._generation += 1  # any in-flight result becomes stale immediately
        if self._process_worker is not None and self._process_worker.isRunning():
            self._process_worker.cancel()
        for worker in (self._load_worker, self._process_worker):
            if worker is not None and worker.isRunning():
                worker.wait(3000)  # bounded wait; these are short (single-image) jobs
        super().closeEvent(event)


def run():
    import sys
    from PySide6.QtCore import Qt as _Qt
    from PySide6.QtGui import QGuiApplication
    # High-DPI scaling (spec #46): Qt6/PySide6 scales by default, but an
    # explicit rounding policy avoids blurry fractional-scale rendering
    # (e.g. 125%/150% Windows display scaling) that the default policy
    # can produce.
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        _Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    icon_path = _app_resource_path("assets", "icon.ico")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
