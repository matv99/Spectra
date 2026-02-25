from __future__ import annotations

import colorsys
import csv
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QPoint, QPointF, QRectF, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import (
    QBrush,
    QColor,
    QGradient,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton as QtPushButton,
    QSlider,
    QSplitter,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .audio import TimelineAudioPlayer
from .loader import build_audio_spectrogram_tile, load_kit_dataset
from .models import KitDataset


class QPushButton(QtPushButton):
    """Custom button with a subtle animated radial glow that follows the cursor on hover."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.setMouseTracking(True)
        self._glow_hover = False
        self._glow_pos = None
        self._glow_target = None
        self._glow_timer = QTimer(self)
        self._glow_timer.setInterval(16)
        self._glow_timer.timeout.connect(self._tick_glow)

    def _default_glow_point(self):
        r = self.rect()
        return r.bottomRight() - QPoint(8, 8)

    def _ensure_glow_points(self) -> None:
        if self._glow_pos is None:
            p = self._default_glow_point()
            self._glow_pos = QPointF(float(p.x()), float(p.y()))
        if self._glow_target is None:
            p = self._default_glow_point()
            self._glow_target = QPointF(float(p.x()), float(p.y()))

    def enterEvent(self, event) -> None:  # noqa: N802
        self._glow_hover = True
        self._ensure_glow_points()
        self._start_glow_timer()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._glow_hover = False
        self._set_glow_target(self._default_glow_point())
        self._start_glow_timer()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.isEnabled():
            try:
                self._set_glow_target(event.position())
                self._start_glow_timer()
            except Exception:
                pass
        super().mouseMoveEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._glow_hover:
            p = self._default_glow_point()
            self._glow_pos = QPointF(float(p.x()), float(p.y()))
            self._glow_target = QPointF(float(p.x()), float(p.y()))
            self.update()

    def _set_glow_target(self, pos) -> None:
        self._ensure_glow_points()
        try:
            x = float(pos.x())
            y = float(pos.y())
        except Exception:
            return
        r = self.rect().adjusted(2, 2, -2, -2)
        x = max(float(r.left()), min(float(r.right()), x))
        y = max(float(r.top()), min(float(r.bottom()), y))
        self._glow_target = QPointF(x, y)

    def _start_glow_timer(self) -> None:
        if not self.isEnabled():
            return
        if not self._glow_timer.isActive():
            self._glow_timer.start()

    def _tick_glow(self) -> None:
        if not self.isVisible():
            self._glow_timer.stop()
            return
        self._ensure_glow_points()
        pos = self._glow_pos
        target = self._glow_target
        if pos is None or target is None:
            self._glow_timer.stop()
            return
        dx = float(target.x() - pos.x())
        dy = float(target.y() - pos.y())
        dist2 = (dx * dx) + (dy * dy)
        # Slightly slower easing for a damped premium feel.
        alpha = 0.14 if self._glow_hover else 0.12
        self._glow_pos = QPointF(pos.x() + dx * alpha, pos.y() + dy * alpha)
        self.update()
        if dist2 < 0.35 and not self._glow_hover:
            self._glow_timer.stop()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if self.width() < 8 or self.height() < 8:
            return
        self._ensure_glow_points()
        if self._glow_pos is None:
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rr = 8.0 if bool(self.property("compact")) else 10.0
        rect = self.rect().adjusted(1, 1, -1, -1)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(rect), rr, rr)
        p.setClipPath(clip)

        pal = self.palette()
        accent = pal.color(pal.ColorRole.Highlight)
        if not accent.isValid():
            accent = QColor("#4aa3ff")
        accent.setAlpha(44 if self._glow_hover else 26)
        edge_light = QColor(255, 255, 255, 18 if self._glow_hover else 10)

        center = self._glow_pos
        radius = max(22.0, float(max(self.width(), self.height())) * (0.95 if self._glow_hover else 0.85))
        glow = QRadialGradient(center, radius)
        glow.setColorAt(0.0, accent)
        glow.setColorAt(0.45, QColor(accent.red(), accent.green(), accent.blue(), max(0, accent.alpha() - 18)))
        glow.setColorAt(1.0, QColor(accent.red(), accent.green(), accent.blue(), 0))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
        p.fillRect(rect, glow)

        # Subtle contour highlight so controls feel less flat.
        contour = QLinearGradient(rect.topLeft(), rect.bottomRight())
        contour.setColorAt(0.0, edge_light)
        contour.setColorAt(0.55, QColor(255, 255, 255, 0))
        contour.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(rect, contour)


class TimelinePlotWidget(pg.PlotWidget):
    timeHovered = Signal(float)
    timeDoubleClicked = Signal(float)
    timeClicked = Signal(float)
    shiftDragSelection = Signal(float, float, bool)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._shift_drag_active = False
        self._shift_drag_anchor_ts: float | None = None
        self._left_press_x: float | None = None
        self._left_press_scene_pos = None
        self._left_dragging = False
        self.setMouseTracking(True)
        self.scene().sigMouseMoved.connect(self._on_scene_mouse_moved)
        self.scene().sigMouseClicked.connect(self._on_scene_mouse_clicked)

    def _map_scene_to_x(self, scene_pos) -> float | None:
        vb = self.getPlotItem().vb
        if not vb.sceneBoundingRect().contains(scene_pos):
            return None
        point = vb.mapSceneToView(scene_pos)
        return float(point.x())

    def _on_scene_mouse_moved(self, scene_pos) -> None:
        x = self._map_scene_to_x(scene_pos)
        if x is not None:
            self.timeHovered.emit(x)

    def _on_scene_mouse_clicked(self, event) -> None:
        try:
            is_double = bool(event.double())
            button = event.button()
            scene_pos = event.scenePos()
        except Exception:
            return
        if button != Qt.MouseButton.LeftButton:
            return
        x = self._map_scene_to_x(scene_pos)
        if x is not None and is_double:
            self.timeDoubleClicked.emit(x)

    def _scene_x_from_mouse_event(self, event) -> float | None:
        try:
            posf = event.position()
            scene_pos = self.mapToScene(posf.toPoint())
        except Exception:
            try:
                scene_pos = self.mapToScene(event.pos())
            except Exception:
                return None
        return self._map_scene_to_x(scene_pos)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        try:
            shift_down = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            is_left = event.button() == Qt.MouseButton.LeftButton
        except Exception:
            shift_down = False
            is_left = False
        if shift_down and is_left:
            x = self._scene_x_from_mouse_event(event)
            if x is not None:
                self._shift_drag_active = True
                self._shift_drag_anchor_ts = x
                self.shiftDragSelection.emit(x, x, False)
                event.accept()
                return
        if is_left:
            x = self._scene_x_from_mouse_event(event)
            self._left_press_x = x
            try:
                self._left_press_scene_pos = event.position()
            except Exception:
                self._left_press_scene_pos = None
            self._left_dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._shift_drag_active and self._shift_drag_anchor_ts is not None:
            x = self._scene_x_from_mouse_event(event)
            if x is not None:
                self.shiftDragSelection.emit(self._shift_drag_anchor_ts, x, False)
            event.accept()
            return
        if self._left_press_scene_pos is not None:
            try:
                cur = event.position()
                if (cur - self._left_press_scene_pos).manhattanLength() >= 4:
                    self._left_dragging = True
                    self.setCursor(Qt.CursorShape.ClosedHandCursor)
            except Exception:
                pass
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._shift_drag_active and self._shift_drag_anchor_ts is not None:
            x = self._scene_x_from_mouse_event(event)
            anchor = self._shift_drag_anchor_ts
            self._shift_drag_active = False
            self._shift_drag_anchor_ts = None
            if x is not None:
                self.shiftDragSelection.emit(anchor, x, True)
            event.accept()
            return
        emit_click = False
        click_x = self._left_press_x
        try:
            is_left = event.button() == Qt.MouseButton.LeftButton
        except Exception:
            is_left = False
        if is_left and click_x is not None and not self._left_dragging:
            emit_click = True
        self._left_press_x = None
        self._left_press_scene_pos = None
        self._left_dragging = False
        self.setCursor(Qt.CursorShape.IBeamCursor)
        if emit_click and click_x is not None:
            self.timeClicked.emit(click_x)
        super().mouseReleaseEvent(event)

    def enterEvent(self, event) -> None:  # noqa: N802
        self.setCursor(Qt.CursorShape.IBeamCursor)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.setCursor(Qt.CursorShape.ArrowCursor)
        super().leaveEvent(event)


class SpectrogramColorKey(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._lut = np.zeros((256, 4), dtype=np.uint8)
        self._levels = (0.0, 1.0)
        self._theme_dark = True
        self.setMinimumWidth(46)
        self.setMaximumWidth(58)

    def set_state(self, lut: np.ndarray | None, levels: tuple[float, float] | None, dark: bool) -> None:
        if isinstance(lut, np.ndarray) and lut.ndim == 2 and lut.shape[1] >= 3:
            self._lut = np.asarray(lut, dtype=np.uint8)
        if levels is not None:
            self._levels = (float(levels[0]), float(levels[1]))
        self._theme_dark = bool(dark)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        _ = event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(2, 2, -2, -2)
        if rect.width() <= 0 or rect.height() <= 0:
            return

        bg = QColor("#0f1823" if self._theme_dark else "#f5f9fd")
        border = QColor("#2a3a4a" if self._theme_dark else "#cad6e2")
        text = QColor("#cfe0f2" if self._theme_dark else "#1f3347")
        tick = QColor("#7fa1c3" if self._theme_dark else "#5f7d98")

        card = QPainterPath()
        card.addRoundedRect(rect, 8, 8)
        painter.fillPath(card, bg)
        painter.setPen(QPen(border, 1))
        painter.drawPath(card)

        grad_rect = rect.adjusted(7, 8, -20, -8)
        if grad_rect.width() < 8:
            grad_rect.setWidth(8)
        if grad_rect.height() < 16:
            return

        lut = self._lut if isinstance(self._lut, np.ndarray) and self._lut.size else np.zeros((256, 4), dtype=np.uint8)
        grad = QLinearGradient(grad_rect.left(), grad_rect.bottom(), grad_rect.left(), grad_rect.top())
        n = max(2, int(lut.shape[0]))
        for i in range(n):
            c = lut[min(i, lut.shape[0] - 1)]
            grad.setColorAt(i / float(n - 1), QColor(int(c[0]), int(c[1]), int(c[2]), int(c[3]) if lut.shape[1] > 3 else 255))
        painter.fillRect(grad_rect, grad)
        painter.setPen(QPen(border, 1))
        painter.drawRoundedRect(grad_rect, 4, 4)

        lo, hi = self._levels
        if not np.isfinite(lo):
            lo = 0.0
        if not np.isfinite(hi):
            hi = lo + 1.0
        if hi <= lo:
            hi = lo + 1.0
        ticks = np.linspace(lo, hi, 6)
        painter.setPen(QPen(tick, 1))
        for v in ticks:
            frac = (v - lo) / (hi - lo)
            y = grad_rect.bottom() - frac * grad_rect.height()
            painter.drawLine(grad_rect.right() + 2, int(round(y)), grad_rect.right() + 7, int(round(y)))
        painter.setPen(text)
        for v in ticks:
            frac = (v - lo) / (hi - lo)
            y = grad_rect.bottom() - frac * grad_rect.height()
            painter.drawText(QRectF(grad_rect.right() + 9, y - 8, rect.right() - grad_rect.right() - 10, 16), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, f"{v:.0f}")
        painter.setPen(text)
        painter.drawText(QRectF(rect.left() + 4, rect.top() + 2, rect.width() - 8, 12), Qt.AlignmentFlag.AlignCenter, "dB")


class LevelMeterWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._level = 0.0
        self._peak = 0.0
        self._bg = QColor("#101821")
        self._border = QColor("#223243")
        self._c0 = QColor("#258dff")
        self._c1 = QColor("#40c0ff")
        self.setMinimumSize(58, 20)
        self.setMaximumHeight(22)

    def set_theme_colors(self, bg: str, border: str, c0: str, c1: str) -> None:
        self._bg = QColor(bg)
        self._border = QColor(border)
        self._c0 = QColor(c0)
        self._c1 = QColor(c1)
        self.update()

    def set_level(self, level: float) -> None:
        v = max(0.0, min(1.0, float(level)))
        self._level = v
        if v > self._peak:
            self._peak = v
        else:
            self._peak = max(v, self._peak * 0.96)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        _ = event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = self.rect().adjusted(0, 1, -1, -1)
        if r.width() <= 2 or r.height() <= 2:
            return
        path = QPainterPath()
        path.addRoundedRect(r, 8, 8)
        p.fillPath(path, self._bg)
        p.setPen(QPen(self._border, 1))
        p.drawPath(path)

        inner = r.adjusted(2, 2, -2, -2)
        if inner.width() <= 0 or inner.height() <= 0:
            return
        fill_w = int(round(inner.width() * self._level))
        if fill_w > 0:
            fill = inner.adjusted(0, 0, -(inner.width() - fill_w), 0)
            grad = QLinearGradient(fill.left(), fill.center().y(), fill.right(), fill.center().y())
            grad.setColorAt(0.0, self._c0)
            grad.setColorAt(1.0, self._c1)
            p.fillRect(fill, grad)
        # Peak hold marker
        peak_x = inner.left() + int(round(inner.width() * self._peak))
        peak_x = max(inner.left(), min(inner.right(), peak_x))
        peak_col = QColor(self._c1)
        peak_col.setAlpha(220)
        p.setPen(QPen(peak_col, 1))
        p.drawLine(peak_x, inner.top(), peak_x, inner.bottom())


class KitLoaderWorker(QObject):
    progress = Signal(str, int, int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, kit_path: str | Path) -> None:
        super().__init__()
        self.kit_path = str(kit_path)

    @Slot()
    def run(self) -> None:
        try:
            dataset = load_kit_dataset(
                self.kit_path,
                progress_cb=self._progress_cb,
                spectrogram_cols_per_5min=24,
                spectrogram_fft_size=2048,
                allow_excel_band_spectrogram_fallback=False,
            )
        except Exception:
            self.failed.emit(traceback.format_exc())
            return
        self.finished.emit(dataset)

    def _progress_cb(self, stage: str, done: int, total: int) -> None:
        self.progress.emit(stage, done, total)


class SpectrogramDetailWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        dataset: KitDataset,
        dataset_generation: int,
        request_id: int,
        idxs: list[int],
        cols_per_5min: int,
        fft_size: int,
        expected_rate: int | None,
    ) -> None:
        super().__init__()
        self._dataset = dataset
        self._dataset_generation = int(dataset_generation)
        self._request_id = int(request_id)
        self._idxs = [int(i) for i in idxs]
        self._cols_per_5min = int(cols_per_5min)
        self._fft_size = int(fft_size)
        self._expected_rate = expected_rate

    @Slot()
    def run(self) -> None:
        try:
            rows: list[tuple[int, object, object]] = []
            for idx in self._idxs:
                if idx < 0 or idx >= len(self._dataset.records):
                    continue
                rec = self._dataset.records[idx]
                if not rec.wav_path:
                    continue
                tile, tile_freq = build_audio_spectrogram_tile(
                    rec,
                    cols_per_5min=self._cols_per_5min,
                    fft_size=self._fft_size,
                    expected_rate=self._expected_rate,
                )
                if tile is None:
                    continue
                rows.append((idx, tile, tile_freq))
            self.finished.emit(
                {
                    "dataset_generation": self._dataset_generation,
                    "request_id": self._request_id,
                    "cols_per_5min": self._cols_per_5min,
                    "fft_size": self._fft_size,
                    "rows": rows,
                }
            )
        except Exception:
            self.failed.emit(traceback.format_exc())


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Spectra")
        self.resize(1360, 840)

        self.dataset: KitDataset | None = None
        self._full_dataset: KitDataset | None = None
        self._dataset_generation = 0
        self._load_thread: QThread | None = None
        self._load_worker: KitLoaderWorker | None = None
        self._detail_thread: QThread | None = None
        self._detail_worker: SpectrogramDetailWorker | None = None
        self._detail_job_active = False
        self._detail_request_seq = 0
        self._detail_pending_recompute = False
        self._detail_batch_size = 4
        self._spectrogram_items: list[pg.ImageItem] = []
        self._spectrogram_detail_items: list[pg.ImageItem] = []
        self._spectrogram_detail_cache: dict[tuple[int, int, int], tuple[object, np.ndarray | None]] = {}
        self._spectrogram_visible_levels: tuple[float, float] | None = None
        self._spectrogram_palette_name = "Blue"
        self._spectrogram_freq_scale_mode = "Extended Log"
        self._show_plot_grids = True
        self._follow_playhead = True
        self._follow_mode = "Center Slide"
        self._last_cursor_summary_text = ""
        self._anomaly_row_record_indexes: list[int] = []
        self._hover_ts: float | None = None
        self._last_hover_ui_update_monotonic = 0.0
        self._playhead_ts: float | None = None
        self._buffer_start_ts: float | None = None
        self._buffer_end_ts: float | None = None
        self._audio_level_target = 0.0
        self._audio_level_display = 0.0
        self._syncing_selection_region = False
        self._selection_visible = False
        self._survey_trim_bounds: tuple[float, float] | None = None
        self._last_loop_jump_monotonic = 0.0
        self._theme_name = "dark"
        self._interface_preset_name = "Blue"
        self._interface_tone = 0.10
        self._interface_hue_shift = 0.0
        self._interface_sat_scale = 1.0
        self._interface_tint_strength = 0.10
        self._interface_tint_opacity = 1.0
        self._theme_colors: dict[str, str] = {}
        self._spectrogram_display_freq_range_hz: tuple[float, float] = (10.0, 6000.0)
        self._spectrogram_display_y_range: tuple[float, float] = (0.0, 1.0)
        self._spectro_detail_refresh_timer = QTimer(self)
        self._spectro_detail_refresh_timer.setSingleShot(True)
        self._spectro_detail_refresh_timer.setInterval(140)
        self._spectro_detail_refresh_timer.timeout.connect(self._refresh_spectrogram_detail_for_view)
        self._viewport_anim_timer = QTimer(self)
        self._viewport_anim_timer.setInterval(16)
        self._viewport_anim_timer.timeout.connect(self._tick_viewport_animation)
        self._viewport_target_xrange: tuple[float, float] | None = None
        self._level_meter_timer = QTimer(self)
        self._level_meter_timer.setInterval(16)
        self._level_meter_timer.timeout.connect(self._tick_audio_level_meter)
        self._focused_chart_key: str | None = None
        self._default_plot_split_sizes: list[int] = [110, 390, 240]
        self._waveform_default_min_height = 96
        self._waveform_default_max_height = 150

        self.player = TimelineAudioPlayer(self)
        self.player.playheadTsChanged.connect(self._set_playhead_ts)
        self.player.stateTextChanged.connect(self._on_player_state_text)
        self.player.playbackActiveChanged.connect(self._on_playback_active_changed)
        self.player.errorText.connect(self._on_player_error)
        if hasattr(self.player, "volumeChanged"):
            self.player.volumeChanged.connect(self._on_player_volume_changed)
        if hasattr(self.player, "mutedChanged"):
            self.player.mutedChanged.connect(self._on_player_muted_changed)
        if hasattr(self.player, "bufferWindowChanged"):
            self.player.bufferWindowChanged.connect(self._on_player_buffer_window_changed)

        self._build_ui()
        try:
            self._on_player_volume_changed(self.player.volume())
            self._on_player_muted_changed(self.player.is_muted())
        except Exception:
            pass
        self._apply_style()
        self._connect_shortcuts()

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(10, 8, 10, 8)
        top_layout.setSpacing(6)

        self.open_button = QPushButton("Open Kit Folder")
        self.open_button.setObjectName("AccentButton")
        self.reload_button = QPushButton("Reload")
        self.play_button = QPushButton("Play")
        self.pause_button = QPushButton("Pause")
        self.stop_button = QPushButton("Stop")
        self.mute_button = QPushButton("Mute")
        self.mute_button.setCheckable(True)
        self.mute_button.setProperty("compact", True)
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setObjectName("TransportVolumeSlider")
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(int(round(getattr(self.player, "volume", lambda: 0.95)() * 100.0)))
        self.volume_slider.setFixedWidth(92)
        self.volume_slider.setToolTip("Output Volume")
        self.level_meter = LevelMeterWidget()
        self.level_meter.setToolTip("Playback level")
        self.play_selection_button = QPushButton("Play Sel")
        self.play_selection_button.setObjectName("AccentButton")
        self.mark_in_button = QPushButton("In")
        self.mark_out_button = QPushButton("Out")
        self.clear_selection_button = QPushButton("Clear Sel")
        self.zoom_selection_button = QPushButton("Zoom Sel")
        self.fit_view_button = QPushButton("Fit")
        self.loop_button = QPushButton("Loop")
        self.loop_button.setCheckable(True)
        self.theme_toggle_button = QPushButton("Interface")
        self.theme_toggle_button.setCheckable(False)

        self.path_label = QLabel("No kit loaded")
        self.path_label.setObjectName("PathLabel")
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.transport_status_label = QLabel("Ready")
        self.transport_status_label.setObjectName("MutedLabel")

        self.load_progress = QProgressBar()
        self.load_progress.setMinimum(0)
        self.load_progress.setMaximum(100)
        self.load_progress.setValue(0)
        self.load_progress.setFixedWidth(150)
        self.load_progress.hide()

        top_layout.addWidget(self.open_button)
        top_layout.addWidget(self.reload_button)
        top_layout.addSpacing(8)
        top_layout.addWidget(self.play_button)
        top_layout.addWidget(self.pause_button)
        top_layout.addWidget(self.stop_button)
        top_layout.addSpacing(4)
        top_layout.addWidget(self.mute_button)
        top_layout.addWidget(self.volume_slider)
        top_layout.addWidget(self.level_meter)
        top_layout.addWidget(self.play_selection_button)
        top_layout.addSpacing(6)
        top_layout.addWidget(self.mark_in_button)
        top_layout.addWidget(self.mark_out_button)
        top_layout.addWidget(self.clear_selection_button)
        top_layout.addWidget(self.zoom_selection_button)
        top_layout.addWidget(self.fit_view_button)
        top_layout.addWidget(self.loop_button)
        top_layout.addSpacing(10)
        top_layout.addWidget(self.path_label, 1)
        top_layout.addWidget(self.transport_status_label)
        top_layout.addWidget(self.theme_toggle_button)
        top_layout.addWidget(self.load_progress)

        self.summary_label = QLabel("Load a Nor140 kit folder to view stitched survey data.")
        self.summary_label.setObjectName("SummaryLabel")
        root_layout.addWidget(self.summary_label)
        self.snapshot_label = QLabel("Open a kit to build stitched waveform, spectrogram, trend, and day/night summaries.")
        self.snapshot_label.setObjectName("MutedLabel")
        root_layout.addWidget(self.snapshot_label)

        timecode_bar = QFrame()
        timecode_bar.setObjectName("TimecodeBar")
        timecode_layout = QHBoxLayout(timecode_bar)
        timecode_layout.setContentsMargins(10, 6, 10, 6)
        timecode_layout.setSpacing(8)

        self.timecode_playhead_label = QLabel("Playhead")
        self.timecode_playhead_label.setObjectName("MutedLabel")
        self.timecode_playhead_value = QLabel("--")
        self.timecode_playhead_value.setObjectName("TimecodeValue")
        self.timecode_cursor_label = QLabel("Cursor")
        self.timecode_cursor_label.setObjectName("MutedLabel")
        self.timecode_cursor_value = QLabel("--")
        self.timecode_cursor_value.setObjectName("TimecodeMini")
        self.selection_value_label = QLabel("Selection: --")
        self.selection_value_label.setObjectName("TimecodeMini")
        self.selection_len_label = QLabel("Length: --")
        self.selection_len_label.setObjectName("TimecodeMini")
        self.visible_span_label = QLabel("View: --")
        self.visible_span_label.setObjectName("TimecodeMini")
        self.tool_hint_label = QLabel("Tool: I-cursor (click = playhead, drag = pan, Shift+drag = select)")
        self.tool_hint_label.setObjectName("MutedLabel")
        self.spectrogram_palette_combo = QComboBox()
        self.spectrogram_palette_combo.setObjectName("SpectrogramPaletteCombo")
        self.spectrogram_palette_combo.addItems(
            [
                "Blue",
                "RX Purple",
                "Teal",
                "Heat",
                "Rainbow RGB",
                "Blue Ice",
            ]
        )
        self.spectrogram_palette_combo.setCurrentText(self._spectrogram_palette_name)
        self.spectrogram_palette_combo.setMinimumWidth(138)
        self.spectrogram_scale_combo = QComboBox()
        self.spectrogram_scale_combo.setObjectName("SpectrogramPaletteCombo")
        self.spectrogram_scale_combo.addItems(["Extended Log", "Log", "Linear"])
        self.spectrogram_scale_combo.setCurrentText(self._spectrogram_freq_scale_mode)
        self.spectrogram_scale_combo.setMinimumWidth(116)
        self.spectrogram_settings_label = QLabel(
            "Spectrogram: overview FFT 2048 / adaptive HQ zoom / audio-derived / auto clamp"
        )
        self.spectrogram_settings_label.setObjectName("MutedLabel")
        self.detail_compute_label = QLabel("Detail: Idle")
        self.detail_compute_label.setObjectName("MutedLabel")

        timecode_layout.addWidget(self.timecode_playhead_label)
        timecode_layout.addWidget(self.timecode_playhead_value)
        timecode_layout.addSpacing(8)
        timecode_layout.addWidget(self.timecode_cursor_label)
        timecode_layout.addWidget(self.timecode_cursor_value)
        timecode_layout.addSpacing(8)
        timecode_layout.addWidget(self.selection_value_label)
        timecode_layout.addWidget(self.selection_len_label)
        timecode_layout.addWidget(self.visible_span_label)
        timecode_layout.addStretch(1)
        timecode_layout.addWidget(self.tool_hint_label)
        timecode_layout.addSpacing(10)
        timecode_layout.addWidget(QLabel("Palette"))
        timecode_layout.addWidget(self.spectrogram_palette_combo)
        timecode_layout.addWidget(QLabel("Scale"))
        timecode_layout.addWidget(self.spectrogram_scale_combo)
        timecode_layout.addSpacing(6)
        timecode_layout.addWidget(self.detail_compute_label)
        timecode_layout.addSpacing(6)
        timecode_layout.addWidget(self.spectrogram_settings_label)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root_layout.addWidget(splitter, 1)

        self.plots_splitter = QSplitter(Qt.Orientation.Vertical)
        self.plots_splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.plots_splitter)

        self.waveform_plot = TimelinePlotWidget(axisItems={"bottom": pg.DateAxisItem(orientation="bottom")})
        self.waveform_plot.setObjectName("WaveformPlot")
        self.waveform_plot.setLabel("left", "Wave")
        self.waveform_plot.getPlotItem().hideButtons()
        self.waveform_plot.setMenuEnabled(False)
        self.waveform_plot.setMouseEnabled(x=True, y=False)
        self.waveform_plot.setCursor(Qt.CursorShape.IBeamCursor)
        self.waveform_plot.setYRange(-1.05, 1.05, padding=0.0)
        self.waveform_plot.setMinimumHeight(self._waveform_default_min_height)
        self.waveform_plot.setMaximumHeight(self._waveform_default_max_height)
        self.waveform_plot.setTitle("Waveform")
        self.waveform_plot.getPlotItem().getAxis("bottom").setStyle(showValues=False)
        self.waveform_plot.getPlotItem().getAxis("left").setStyle(showValues=False)

        self.spectro_plot = TimelinePlotWidget(axisItems={"bottom": pg.DateAxisItem(orientation="bottom")})
        self.spectro_plot.setObjectName("SpectroPlot")
        self.spectro_plot.showGrid(x=True, y=True, alpha=0.15)
        self.spectro_plot.setLabel("left", "Frequency", units="Hz")
        self.spectro_plot.getPlotItem().hideButtons()
        self.spectro_plot.setMenuEnabled(False)
        self.spectro_plot.setMouseEnabled(x=True, y=False)
        self.spectro_plot.setCursor(Qt.CursorShape.IBeamCursor)
        try:
            self.spectro_plot.getPlotItem().vb.invertY(False)
        except Exception:
            pass
        self.spectro_plot.getPlotItem().getAxis("bottom").setStyle(showValues=False)

        self.metrics_plot = TimelinePlotWidget(axisItems={"bottom": pg.DateAxisItem(orientation="bottom")})
        self.metrics_plot.setObjectName("MetricsPlot")
        self.metrics_plot.showGrid(x=True, y=True, alpha=0.14)
        self.metrics_plot.setLabel("left", "Noise Level", units="dB")
        self.metrics_plot.setLabel("bottom", "Time")
        self.metrics_plot.setTitle("Noise Data")
        self.metrics_plot.getPlotItem().hideButtons()
        self.metrics_plot.setMenuEnabled(False)
        self.metrics_plot.setMouseEnabled(x=True, y=False)
        self.metrics_plot.setCursor(Qt.CursorShape.IBeamCursor)
        self.spectro_plot.setXLink(self.waveform_plot)
        self.metrics_plot.setXLink(self.waveform_plot)

        self.waveform_container = self.waveform_plot
        self.plots_splitter.addWidget(self.waveform_container)
        spectro_panel = QWidget()
        spectro_panel.setObjectName("SpectroPanel")
        spectro_panel_layout = QHBoxLayout(spectro_panel)
        spectro_panel_layout.setContentsMargins(0, 0, 0, 0)
        spectro_panel_layout.setSpacing(6)
        spectro_panel_layout.addWidget(self.spectro_plot, 1)
        self.spectrogram_color_key = SpectrogramColorKey()
        self.spectrogram_color_key.setObjectName("SpectrogramColorKey")
        spectro_panel_layout.addWidget(self.spectrogram_color_key, 0)
        self.spectro_container = spectro_panel
        self.metrics_container = self.metrics_plot
        self.plots_splitter.addWidget(self.spectro_container)
        self.plots_splitter.addWidget(self.metrics_container)
        self.plots_splitter.setSizes([96, 360, 224])

        side_panel = QWidget()
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(8)

        cursor_box = QFrame()
        cursor_box.setObjectName("Card")
        cursor_layout = QVBoxLayout(cursor_box)
        cursor_layout.setContentsMargins(10, 8, 10, 8)
        cursor_layout.setSpacing(5)
        cursor_title = QLabel("Inspector")
        cursor_title.setObjectName("PanelTitle")
        self.cursor_time_label = QLabel("Cursor: -")
        self.cursor_time_label.setObjectName("InspectorStamp")

        chip_grid = QGridLayout()
        chip_grid.setContentsMargins(0, 0, 0, 0)
        chip_grid.setHorizontalSpacing(6)
        chip_grid.setVerticalSpacing(4)
        self.cursor_metric_laeq = QLabel("LAeq --")
        self.cursor_metric_lafmax = QLabel("LAFmax --")
        self.cursor_metric_la10 = QLabel("LA10 --")
        self.cursor_metric_la90 = QLabel("LA90 --")
        self.cursor_metric_delta = QLabel("Δ --")
        for chip in (
            self.cursor_metric_laeq,
            self.cursor_metric_lafmax,
            self.cursor_metric_la10,
            self.cursor_metric_la90,
            self.cursor_metric_delta,
        ):
            chip.setObjectName("MetricChip")
            chip.setMinimumHeight(22)
        chip_grid.addWidget(self.cursor_metric_laeq, 0, 0)
        chip_grid.addWidget(self.cursor_metric_lafmax, 0, 1)
        chip_grid.addWidget(self.cursor_metric_la10, 1, 0)
        chip_grid.addWidget(self.cursor_metric_la90, 1, 1)
        chip_grid.addWidget(self.cursor_metric_delta, 2, 0, 1, 2)

        self.cursor_file_label = QLabel("NBF: -")
        self.cursor_file_label.setObjectName("CompactInfo")
        self.cursor_file_label.setWordWrap(False)
        self.cursor_audio_label = QLabel("WAV: -")
        self.cursor_audio_label.setObjectName("CompactInfoMuted")
        self.cursor_audio_label.setWordWrap(False)
        self.cursor_audio_label.setToolTip("")
        self.cursor_file_label.setToolTip("")
        cursor_layout.addWidget(cursor_title)
        cursor_layout.addWidget(self.cursor_time_label)
        cursor_layout.addLayout(chip_grid)
        cursor_layout.addWidget(self.cursor_file_label)
        cursor_layout.addWidget(self.cursor_audio_label)
        side_layout.addWidget(cursor_box)

        quick_tools_box = QFrame()
        quick_tools_box.setObjectName("Card")
        quick_tools_layout = QVBoxLayout(quick_tools_box)
        quick_tools_layout.setContentsMargins(10, 8, 10, 8)
        quick_tools_layout.setSpacing(4)
        quick_title = QLabel("Quick Tools")
        quick_title.setObjectName("PanelTitle")
        quick_tools_layout.addWidget(quick_title)

        nav_row = QGridLayout()
        nav_row.setContentsMargins(0, 0, 0, 0)
        nav_row.setHorizontalSpacing(4)
        nav_row.setVerticalSpacing(4)
        self.prev_anomaly_button = QPushButton("Prev Anom")
        self.next_anomaly_button = QPushButton("Next Anom")
        self.prev_audio_button = QPushButton("Prev Audio")
        self.next_audio_button = QPushButton("Next Audio")
        self.snap_selection_button = QPushButton("Snap Sel")
        self.apply_trim_button = QPushButton("Trim = Sel")
        self.clear_trim_button = QPushButton("Clear Trim")
        for i, btn in enumerate(
            [
                self.prev_anomaly_button,
                self.next_anomaly_button,
                self.prev_audio_button,
                self.next_audio_button,
                self.snap_selection_button,
                self.apply_trim_button,
                self.clear_trim_button,
            ]
        ):
            btn.setProperty("compact", True)
            if i < 4:
                nav_row.addWidget(btn, i // 2, i % 2)
            elif i == 4:
                nav_row.addWidget(btn, 2, 0, 1, 2)
            elif i == 5:
                nav_row.addWidget(btn, 3, 0)
            else:
                nav_row.addWidget(btn, 3, 1)
        quick_tools_layout.addLayout(nav_row)

        self.trim_status_label = QLabel("Survey Trim: Full dataset")
        self.trim_status_label.setObjectName("MutedLabel")
        quick_tools_layout.addWidget(self.trim_status_label)

        sel_preset_row = QHBoxLayout()
        sel_preset_row.setContentsMargins(0, 0, 0, 0)
        sel_preset_row.setSpacing(4)
        self.sel_30s_button = QPushButton("30s")
        self.sel_1m_button = QPushButton("1m")
        self.sel_5m_button = QPushButton("5m")
        for btn in (self.sel_30s_button, self.sel_1m_button, self.sel_5m_button):
            btn.setProperty("compact", True)
            sel_preset_row.addWidget(btn)
        quick_tools_layout.addLayout(sel_preset_row)

        copy_row = QGridLayout()
        copy_row.setContentsMargins(0, 0, 0, 0)
        copy_row.setHorizontalSpacing(4)
        copy_row.setVerticalSpacing(4)
        self.copy_cursor_button = QPushButton("Copy Cursor")
        self.copy_selection_button = QPushButton("Copy Sel")
        self.copy_preset_button = QPushButton("Copy Preset")
        self.export_anomalies_button = QPushButton("Export CSV")
        for i, btn in enumerate(
            [self.copy_cursor_button, self.copy_selection_button, self.copy_preset_button, self.export_anomalies_button]
        ):
            btn.setProperty("compact", True)
            copy_row.addWidget(btn, i // 2, i % 2)
        quick_tools_layout.addLayout(copy_row)

        toggle_grid = QGridLayout()
        toggle_grid.setContentsMargins(0, 0, 0, 0)
        toggle_grid.setHorizontalSpacing(4)
        toggle_grid.setVerticalSpacing(4)
        self.toggle_laeq_button = QPushButton("LAeq")
        self.toggle_la10_button = QPushButton("LA10")
        self.toggle_la90_button = QPushButton("LA90")
        self.toggle_lafmax_button = QPushButton("LAFmax")
        self.toggle_grid_button = QPushButton("Grid")
        self.follow_playhead_button = QPushButton("Follow")
        for btn in (
            self.toggle_laeq_button,
            self.toggle_la10_button,
            self.toggle_la90_button,
            self.toggle_lafmax_button,
            self.toggle_grid_button,
            self.follow_playhead_button,
        ):
            btn.setCheckable(True)
            btn.setChecked(True)
            btn.setProperty("compact", True)
        self.follow_playhead_button.setChecked(True)
        toggle_grid.addWidget(self.toggle_laeq_button, 0, 0)
        toggle_grid.addWidget(self.toggle_la10_button, 0, 1)
        toggle_grid.addWidget(self.toggle_la90_button, 0, 2)
        toggle_grid.addWidget(self.toggle_lafmax_button, 1, 0)
        toggle_grid.addWidget(self.toggle_grid_button, 1, 1)
        toggle_grid.addWidget(self.follow_playhead_button, 1, 2)
        quick_tools_layout.addLayout(toggle_grid)

        follow_mode_row = QHBoxLayout()
        follow_mode_row.setContentsMargins(0, 0, 0, 0)
        follow_mode_row.setSpacing(4)
        follow_mode_lbl = QLabel("Follow Mode")
        follow_mode_lbl.setObjectName("MutedLabel")
        self.follow_mode_combo = QComboBox()
        self.follow_mode_combo.setProperty("compact", True)
        self.follow_mode_combo.addItems(["Center Slide", "Sweep Catch-up", "Off"])
        self.follow_mode_combo.setCurrentText(self._follow_mode)
        follow_mode_row.addWidget(follow_mode_lbl)
        follow_mode_row.addWidget(self.follow_mode_combo, 1)
        quick_tools_layout.addLayout(follow_mode_row)

        preset_ctrl_row = QGridLayout()
        preset_ctrl_row.setContentsMargins(0, 0, 0, 0)
        preset_ctrl_row.setHorizontalSpacing(4)
        preset_ctrl_row.setVerticalSpacing(4)
        night_thr_lbl = QLabel("Night >")
        night_thr_lbl.setObjectName("MutedLabel")
        self.night_threshold_spin = QDoubleSpinBox()
        self.night_threshold_spin.setDecimals(1)
        self.night_threshold_spin.setRange(40.0, 120.0)
        self.night_threshold_spin.setSingleStep(1.0)
        self.night_threshold_spin.setValue(80.0)
        self.night_threshold_spin.setSuffix(" dB")
        self.night_threshold_spin.setProperty("compact", True)
        nth_lbl = QLabel("Nth")
        nth_lbl.setObjectName("MutedLabel")
        self.night_nth_spin = QSpinBox()
        self.night_nth_spin.setRange(1, 100)
        self.night_nth_spin.setValue(11)
        self.night_nth_spin.setProperty("compact", True)
        preset_ctrl_row.addWidget(night_thr_lbl, 0, 0)
        preset_ctrl_row.addWidget(self.night_threshold_spin, 0, 1)
        preset_ctrl_row.addWidget(nth_lbl, 0, 2)
        preset_ctrl_row.addWidget(self.night_nth_spin, 0, 3)
        quick_tools_layout.addLayout(preset_ctrl_row)

        self.quick_status_label = QLabel("Ready")
        self.quick_status_label.setObjectName("MutedLabel")
        quick_tools_layout.addWidget(self.quick_status_label)
        side_layout.addWidget(quick_tools_box)

        selection_summary_box = QFrame()
        selection_summary_box.setObjectName("Card")
        selection_summary_layout = QVBoxLayout(selection_summary_box)
        selection_summary_layout.setContentsMargins(10, 8, 10, 8)
        selection_summary_layout.setSpacing(4)
        selection_summary_title = QLabel("Selection Summary")
        selection_summary_title.setObjectName("PanelTitle")
        selection_summary_subtitle = QLabel("Shift+drag any plot to select a time window.")
        selection_summary_subtitle.setObjectName("MutedLabel")
        self.selection_summary_text = QPlainTextEdit()
        self.selection_summary_text.setObjectName("ReportText")
        self.selection_summary_text.setReadOnly(True)
        self.selection_summary_text.setPlaceholderText("Selection metrics will appear here.")
        self.selection_summary_text.setMaximumBlockCount(200)
        selection_summary_layout.addWidget(selection_summary_title)
        selection_summary_layout.addWidget(selection_summary_subtitle)
        selection_summary_layout.addWidget(self.selection_summary_text)

        preset_box = QFrame()
        preset_box.setObjectName("Card")
        preset_layout = QVBoxLayout(preset_box)
        preset_layout.setContentsMargins(10, 8, 10, 8)
        preset_layout.setSpacing(4)
        preset_title = QLabel("Day / Night Presets")
        preset_title.setObjectName("PanelTitle")
        preset_subtitle = QLabel("Summaries for 07:00-23:00 and 23:00-07:00 across all monitored periods.")
        preset_subtitle.setObjectName("MutedLabel")
        self.run_presets_button = QPushButton("Run Day/Night Summary")
        self.run_presets_button.setObjectName("AccentButton")
        self.preset_summary_text = QPlainTextEdit()
        self.preset_summary_text.setObjectName("ReportText")
        self.preset_summary_text.setReadOnly(True)
        self.preset_summary_text.setPlaceholderText("Preset summaries will appear here.")
        self.preset_summary_text.setMaximumBlockCount(500)
        preset_layout.addWidget(preset_title)
        preset_layout.addWidget(preset_subtitle)
        preset_layout.addWidget(self.run_presets_button)
        preset_layout.addWidget(self.preset_summary_text)

        anomalies_box = QFrame()
        anomalies_box.setObjectName("Card")
        anomalies_layout = QVBoxLayout(anomalies_box)
        anomalies_layout.setContentsMargins(10, 8, 10, 8)
        anomalies_layout.setSpacing(6)
        anomalies_title = QLabel("Unusual Periods")
        anomalies_title.setObjectName("PanelTitle")
        anomalies_subtitle = QLabel("Double-click a row to move playhead to that 5-minute interval.")
        anomalies_subtitle.setObjectName("MutedLabel")
        self.anomaly_table = QTableWidget(0, 6)
        self.anomaly_table.setHorizontalHeaderLabels(["Time", "LAeq", "LAFmax", "LA90", "Delta", "Flag"])
        self.anomaly_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.anomaly_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.anomaly_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.anomaly_table.setAlternatingRowColors(True)
        self.anomaly_table.verticalHeader().setVisible(False)
        self.anomaly_table.horizontalHeader().setStretchLastSection(True)
        self.anomaly_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        anomalies_layout.addWidget(anomalies_title)
        anomalies_layout.addWidget(anomalies_subtitle)
        anomalies_layout.addWidget(self.anomaly_table, 1)

        notes_box = QFrame()
        notes_box.setObjectName("Card")
        notes_layout = QVBoxLayout(notes_box)
        notes_layout.setContentsMargins(10, 8, 10, 8)
        notes_layout.setSpacing(4)
        notes_title = QLabel("Load Notes")
        notes_title.setObjectName("PanelTitle")
        self.notes_text = QPlainTextEdit()
        self.notes_text.setObjectName("NotesText")
        self.notes_text.setReadOnly(True)
        self.notes_text.setPlaceholderText("Notes and parser messages will appear here.")
        notes_layout.addWidget(notes_title)
        notes_layout.addWidget(self.notes_text)

        self.side_tabs = QTabWidget()
        self.side_tabs.setObjectName("InspectorTabs")
        self.side_tabs.setDocumentMode(True)
        self.side_tabs.setMovable(False)
        self.side_tabs.addTab(selection_summary_box, "Selection")
        self.side_tabs.addTab(preset_box, "Presets")
        self.side_tabs.addTab(anomalies_box, "Anomalies")
        self.side_tabs.addTab(notes_box, "Notes")
        self.side_tabs.addTab(self._build_interface_tab(), "Interface")
        side_layout.addWidget(self.side_tabs, 1)

        splitter.addWidget(side_panel)
        splitter.setSizes([1040, 300])

        root_layout.addWidget(top_bar)
        root_layout.addWidget(timecode_bar)

        self._build_plot_items()
        self._install_chart_title_focus_toggles()

        self.open_button.clicked.connect(self._choose_kit_folder)
        self.reload_button.clicked.connect(self._reload_current_kit)
        self.play_button.clicked.connect(self._play_from_playhead)
        self.pause_button.clicked.connect(self.player.pause)
        self.stop_button.clicked.connect(self.player.stop)
        self.mute_button.toggled.connect(self._on_mute_toggled)
        self.volume_slider.valueChanged.connect(self._on_volume_slider_changed)
        self.play_selection_button.clicked.connect(self._play_selection)
        self.mark_in_button.clicked.connect(self._mark_selection_in)
        self.mark_out_button.clicked.connect(self._mark_selection_out)
        self.clear_selection_button.clicked.connect(self._clear_selection)
        self.zoom_selection_button.clicked.connect(self._zoom_to_selection)
        self.fit_view_button.clicked.connect(self._fit_full_view)
        self.loop_button.toggled.connect(self._on_loop_toggled)
        self.theme_toggle_button.clicked.connect(self._open_interface_tab)
        self.run_presets_button.clicked.connect(self._run_day_night_presets)
        self.spectrogram_palette_combo.currentTextChanged.connect(self._on_spectrogram_palette_changed)
        self.spectrogram_scale_combo.currentTextChanged.connect(self._on_spectrogram_scale_mode_changed)

        self.waveform_plot.timeHovered.connect(self._on_plot_hover)
        self.spectro_plot.timeHovered.connect(self._on_plot_hover)
        self.metrics_plot.timeHovered.connect(self._on_plot_hover)
        self.waveform_plot.timeClicked.connect(self._on_plot_click_place_playhead)
        self.spectro_plot.timeClicked.connect(self._on_plot_click_place_playhead)
        self.metrics_plot.timeClicked.connect(self._on_plot_click_place_playhead)
        self.waveform_plot.shiftDragSelection.connect(self._on_shift_drag_selection)
        self.spectro_plot.shiftDragSelection.connect(self._on_shift_drag_selection)
        self.metrics_plot.shiftDragSelection.connect(self._on_shift_drag_selection)
        self.waveform_plot.timeDoubleClicked.connect(self._on_spectrogram_double_click)
        self.spectro_plot.timeDoubleClicked.connect(self._on_spectrogram_double_click)
        self.metrics_plot.timeDoubleClicked.connect(self._on_spectrogram_double_click)
        self.anomaly_table.cellDoubleClicked.connect(self._on_anomaly_double_clicked)
        self.waveform_plot.getPlotItem().vb.sigXRangeChanged.connect(self._on_visible_xrange_changed)
        self.spectro_plot.getPlotItem().vb.sigXRangeChanged.connect(self._on_visible_xrange_changed)
        self.metrics_plot.getPlotItem().vb.sigXRangeChanged.connect(self._on_visible_xrange_changed)

        self.prev_anomaly_button.clicked.connect(lambda: self._jump_anomaly_row(-1))
        self.next_anomaly_button.clicked.connect(lambda: self._jump_anomaly_row(+1))
        self.prev_audio_button.clicked.connect(lambda: self._jump_audio_interval(-1))
        self.next_audio_button.clicked.connect(lambda: self._jump_audio_interval(+1))
        self.snap_selection_button.clicked.connect(self._snap_selection_to_intervals)
        self.apply_trim_button.clicked.connect(self._apply_survey_trim_from_selection)
        self.clear_trim_button.clicked.connect(self._clear_survey_trim)
        self.sel_30s_button.clicked.connect(lambda: self._set_selection_preset(30.0))
        self.sel_1m_button.clicked.connect(lambda: self._set_selection_preset(60.0))
        self.sel_5m_button.clicked.connect(lambda: self._set_selection_preset(300.0))
        self.copy_cursor_button.clicked.connect(self._copy_cursor_info)
        self.copy_selection_button.clicked.connect(self._copy_selection_summary)
        self.copy_preset_button.clicked.connect(self._copy_preset_summary)
        self.export_anomalies_button.clicked.connect(self._export_anomalies_csv)

        self.toggle_laeq_button.toggled.connect(lambda checked: self._set_series_visible("laeq", checked))
        self.toggle_la10_button.toggled.connect(lambda checked: self._set_series_visible("la10", checked))
        self.toggle_la90_button.toggled.connect(lambda checked: self._set_series_visible("la90", checked))
        self.toggle_lafmax_button.toggled.connect(lambda checked: self._set_series_visible("lafmax", checked))
        self.toggle_grid_button.toggled.connect(self._set_plot_grids_enabled)
        self.follow_playhead_button.toggled.connect(self._set_follow_playhead)
        self.follow_mode_combo.currentTextChanged.connect(self._on_follow_mode_changed)

        self.night_threshold_spin.valueChanged.connect(self._on_night_summary_controls_changed)
        self.night_nth_spin.valueChanged.connect(self._on_night_summary_controls_changed)

    def _build_plot_items(self) -> None:
        self.waveform_pos_curve = self.waveform_plot.plot([], [], pen=pg.mkPen("#5ab8ff", width=1.2))
        self.waveform_neg_curve = self.waveform_plot.plot([], [], pen=pg.mkPen("#5ab8ff", width=1.0))
        self.waveform_zero_line = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("#304455", width=1))
        self.waveform_zero_line.setZValue(2)
        self.waveform_plot.addItem(self.waveform_zero_line)
        self.waveform_fill_item = pg.FillBetweenItem(
            self.waveform_pos_curve,
            self.waveform_neg_curve,
            brush=pg.mkBrush(90, 184, 255, 55),
        )
        self.waveform_fill_item.setZValue(1)
        self.waveform_plot.addItem(self.waveform_fill_item)

        self.metrics_legend = self.metrics_plot.addLegend(offset=(10, 10))
        self.laeq_curve = self.metrics_plot.plot(
            [],
            [],
            pen=pg.mkPen("#26c96f", width=1.8),
            name="LAeq,T",
        )
        self.la10_curve = self.metrics_plot.plot(
            [],
            [],
            pen=pg.mkPen("#5ea8ff", width=1.6),
            name="LA10",
        )
        self.la90_curve = self.metrics_plot.plot(
            [],
            [],
            pen=pg.mkPen("#7ad7ff", width=1.6),
            name="LA90",
        )
        self.lafmax_curve = self.metrics_plot.plot(
            [],
            [],
            pen=pg.mkPen(255, 78, 78, 210, width=1.35),
            connect="finite",
            name="LAFmax",
        )
        self.lafmax_points = self.metrics_plot.plot(
            [],
            [],
            pen=None,
            symbol="o",
            symbolBrush=pg.mkBrush(255, 78, 78, 165),
            symbolPen=None,
            symbolSize=3,
        )
        for item in (
            self.waveform_pos_curve,
            self.waveform_neg_curve,
            self.laeq_curve,
            self.la10_curve,
            self.la90_curve,
            self.lafmax_curve,
        ):
            try:
                item.setClipToView(True)
            except Exception:
                pass
            try:
                item.setDownsampling(auto=True, method="peak")
            except Exception:
                pass
        try:
            self.lafmax_points.setClipToView(True)
        except Exception:
            pass

        self.cursor_line_wave = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#8f9ca7", width=1, style=Qt.PenStyle.DashLine))
        self.cursor_line_top = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#8f9ca7", width=1, style=Qt.PenStyle.DashLine))
        self.cursor_line_bottom = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#8f9ca7", width=1, style=Qt.PenStyle.DashLine))
        self.playhead_line_wave = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#ffb454", width=2))
        self.playhead_line_top = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#ffb454", width=2))
        self.playhead_line_bottom = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#ffb454", width=2))
        self.selection_region_wave = pg.LinearRegionItem(values=(0.0, 1.0), orientation="vertical", movable=True)
        self.selection_region_top = pg.LinearRegionItem(values=(0.0, 1.0), orientation="vertical", movable=True)
        self.selection_region_bottom = pg.LinearRegionItem(values=(0.0, 1.0), orientation="vertical", movable=True)

        for line in (self.cursor_line_wave, self.playhead_line_wave):
            line.setZValue(10)
            self.waveform_plot.addItem(line)
        for line in (self.cursor_line_top, self.playhead_line_top):
            line.setZValue(10)
            self.spectro_plot.addItem(line)
        for line in (self.cursor_line_bottom, self.playhead_line_bottom):
            line.setZValue(10)
            self.metrics_plot.addItem(line)

        self.selection_region_wave.setZValue(7)
        self.selection_region_top.setZValue(7)
        self.selection_region_bottom.setZValue(7)
        self.waveform_plot.addItem(self.selection_region_wave)
        self.spectro_plot.addItem(self.selection_region_top)
        self.metrics_plot.addItem(self.selection_region_bottom)
        self.selection_region_wave.hide()
        self.selection_region_top.hide()
        self.selection_region_bottom.hide()
        self.selection_region_wave.sigRegionChanged.connect(lambda: self._on_selection_region_changed("wave"))
        self.selection_region_top.sigRegionChanged.connect(lambda: self._on_selection_region_changed("top"))
        self.selection_region_bottom.sigRegionChanged.connect(lambda: self._on_selection_region_changed("bottom"))
        self.selection_region_wave.sigRegionChangeFinished.connect(self._on_selection_region_finished)
        self.selection_region_top.sigRegionChangeFinished.connect(self._on_selection_region_finished)
        self.selection_region_bottom.sigRegionChangeFinished.connect(self._on_selection_region_finished)

        self.cursor_line_wave.hide()
        self.cursor_line_top.hide()
        self.cursor_line_bottom.hide()
        self.playhead_line_wave.hide()
        self.playhead_line_top.hide()
        self.playhead_line_bottom.hide()

        self._spectro_lut_dark = self._make_spectrogram_lut(self._spectrogram_palette_name, light=False)
        self._spectro_lut_light = self._make_spectrogram_lut(self._spectrogram_palette_name, light=True)
        self._spectro_lut = self._spectro_lut_dark
        self._build_buffer_overlays()
        self._update_spectrogram_color_key()

    def _build_buffer_overlays(self) -> None:
        self.buffer_region_wave = pg.LinearRegionItem(values=(0.0, 1.0), orientation="vertical", movable=False)
        self.buffer_region_top = pg.LinearRegionItem(values=(0.0, 1.0), orientation="vertical", movable=False)
        self.buffer_region_bottom = pg.LinearRegionItem(values=(0.0, 1.0), orientation="vertical", movable=False)
        for region, plot in (
            (self.buffer_region_wave, self.waveform_plot),
            (self.buffer_region_top, self.spectro_plot),
            (self.buffer_region_bottom, self.metrics_plot),
        ):
            region.setZValue(5)
            plot.addItem(region)
            try:
                region.setMovable(False)
            except Exception:
                pass
            region.hide()
        self._style_buffer_regions()

    def _install_chart_title_focus_toggles(self) -> None:
        self._bind_plot_title_toggle(self.waveform_plot, "waveform")
        self._bind_plot_title_toggle(self.spectro_plot, "spectrogram")
        self._bind_plot_title_toggle(self.metrics_plot, "metrics")

    def _bind_plot_title_toggle(self, plot: pg.PlotWidget, chart_key: str) -> None:
        try:
            title_label = plot.getPlotItem().titleLabel
        except Exception:
            return
        if title_label is None:
            return
        try:
            title_label.setCursor(Qt.CursorShape.PointingHandCursor)
        except Exception:
            pass
        original_mouse_press = getattr(title_label, "mousePressEvent", None)

        def _title_mouse_press(ev):
            try:
                if ev.button() == Qt.MouseButton.LeftButton:
                    self._toggle_chart_focus(chart_key)
                    ev.accept()
                    return
            except Exception:
                pass
            if callable(original_mouse_press):
                original_mouse_press(ev)

        title_label.mousePressEvent = _title_mouse_press

    def _toggle_chart_focus(self, chart_key: str) -> None:
        if self._focused_chart_key == chart_key:
            self._set_chart_focus(None)
            return
        self._set_chart_focus(chart_key)

    def _set_chart_focus(self, chart_key: str | None) -> None:
        if not hasattr(self, "plots_splitter"):
            return
        if chart_key is None:
            self._focused_chart_key = None
            for widget in (self.waveform_container, self.spectro_container, self.metrics_container):
                widget.show()
            self.waveform_plot.setMinimumHeight(self._waveform_default_min_height)
            self.waveform_plot.setMaximumHeight(self._waveform_default_max_height)
            self.plots_splitter.setSizes(self._default_plot_split_sizes)
            self._set_quick_status("Restored stacked chart layout")
            return

        current_sizes = self.plots_splitter.sizes()
        if current_sizes and len(current_sizes) == 3:
            self._default_plot_split_sizes = current_sizes

        self._focused_chart_key = chart_key
        self.waveform_plot.setMinimumHeight(20)
        self.waveform_plot.setMaximumHeight(16777215)

        widget_map = {
            "waveform": self.waveform_container,
            "spectrogram": self.spectro_container,
            "metrics": self.metrics_container,
        }
        for key, widget in widget_map.items():
            widget.setVisible(key == chart_key)

        if chart_key == "waveform":
            self.waveform_plot.setMinimumHeight(200)
        self._set_quick_status(f"Focused {chart_key} chart (click title again to restore)")

    def _build_interface_tab(self) -> QWidget:
        box = QFrame()
        box.setObjectName("Card")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        title = QLabel("Interface")
        title.setObjectName("PanelTitle")
        subtitle = QLabel("Customize UI palette, brightness, hue, saturation and accent strength.")
        subtitle.setObjectName("MutedLabel")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        self.interface_preset_combo = QComboBox()
        self.interface_preset_combo.addItems(
            [
                "Blue",
                "Hawkins",
                "Netflix",
                "Lava",
                "Coral",
                "Azure",
                "Emerald",
                "Crimson",
                "Amber",
                "Mint",
                "Violet",
                "Graphite",
                "Slate",
                "Sand",
                "Ice",
                "Mono",
                "Stone",
                "Fog",
                "Pearl",
                "Carbon",
            ]
        )
        self.interface_preset_combo.setCurrentText(self._interface_preset_name)
        layout.addWidget(self.interface_preset_combo)

        self.interface_tone_slider = QSlider(Qt.Orientation.Horizontal)
        self.interface_tone_slider.setRange(-100, 100)
        self.interface_tone_slider.setValue(int(round(self._interface_tone * 100.0)))
        self.interface_hue_slider = QSlider(Qt.Orientation.Horizontal)
        self.interface_hue_slider.setRange(-180, 180)
        self.interface_hue_slider.setValue(int(round(self._interface_hue_shift)))
        self.interface_sat_slider = QSlider(Qt.Orientation.Horizontal)
        self.interface_sat_slider.setRange(20, 180)
        self.interface_sat_slider.setValue(int(round(self._interface_sat_scale * 100.0)))
        self.interface_tint_slider = QSlider(Qt.Orientation.Horizontal)
        self.interface_tint_slider.setRange(0, 100)
        self.interface_tint_slider.setValue(int(round(self._interface_tint_strength * 100.0)))
        self.interface_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.interface_opacity_slider.setRange(0, 100)
        self.interface_opacity_slider.setValue(int(round(self._interface_tint_opacity * 100.0)))

        self.interface_tone_value = QLabel()
        self.interface_hue_value = QLabel()
        self.interface_sat_value = QLabel()
        self.interface_tint_value = QLabel()
        self.interface_opacity_value = QLabel()
        for label in (
            self.interface_tone_value,
            self.interface_hue_value,
            self.interface_sat_value,
            self.interface_tint_value,
            self.interface_opacity_value,
        ):
            label.setObjectName("CompactInfoMuted")

        slider_rows = [
            ("Dark <-> Light", self.interface_tone_slider, self.interface_tone_value),
            ("Hue", self.interface_hue_slider, self.interface_hue_value),
            ("Saturation", self.interface_sat_slider, self.interface_sat_value),
            ("Accent Layer", self.interface_tint_slider, self.interface_tint_value),
            ("Tint Opacity", self.interface_opacity_slider, self.interface_opacity_value),
        ]
        for row_label, slider, value_label in slider_rows:
            row = QGridLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setHorizontalSpacing(6)
            row.setVerticalSpacing(2)
            lbl = QLabel(row_label)
            lbl.setObjectName("MutedLabel")
            row.addWidget(lbl, 0, 0)
            row.addWidget(value_label, 0, 1, alignment=Qt.AlignmentFlag.AlignRight)
            row.addWidget(slider, 1, 0, 1, 2)
            layout.addLayout(row)

        self.interface_reset_button = QPushButton("Reset Interface")
        self.interface_reset_button.setProperty("compact", True)
        layout.addWidget(self.interface_reset_button)
        layout.addStretch(1)

        self.interface_preset_combo.currentTextChanged.connect(self._on_interface_preset_changed)
        self.interface_tone_slider.valueChanged.connect(self._on_interface_slider_changed)
        self.interface_hue_slider.valueChanged.connect(self._on_interface_slider_changed)
        self.interface_sat_slider.valueChanged.connect(self._on_interface_slider_changed)
        self.interface_tint_slider.valueChanged.connect(self._on_interface_slider_changed)
        self.interface_opacity_slider.valueChanged.connect(self._on_interface_slider_changed)
        self.interface_reset_button.clicked.connect(self._reset_interface_customization)
        self._refresh_interface_slider_labels()
        return box

    def _apply_style(self) -> None:
        self._apply_theme(self._theme_name)

    def _theme_palette(self, theme_name: str) -> dict[str, str]:
        if theme_name == "light":
            base = {
                "app_bg": "#e7edf3",
                "text": "#0b1620",
                "topbar_grad_1": "#f7fafc",
                "topbar_grad_2": "#e7edf5",
                "topbar_border": "#c7d4e1",
                "button_bg": "#ffffff",
                "button_hover": "#f2f7fb",
                "button_pressed": "#e3edf7",
                "button_border": "#b9cad9",
                "button_checked_bg": "#d9ebff",
                "button_checked_border": "#7fb3ee",
                "path": "#173a62",
                "summary": "#30485f",
                "panel_title": "#102131",
                "muted": "#4f667c",
                "card_bg": "#f9fbfd",
                "card_border": "#c8d6e3",
                "editor_bg": "#ffffff",
                "editor_border": "#c4d3e0",
                "selection_bg": "#dcecff",
                "alternate_bg": "#f4f8fc",
                "grid": "#d5e0ea",
                "header_bg": "#edf3f8",
                "header_text": "#21384e",
                "header_divider": "#d1dde8",
                "progress_bg": "#eef4fa",
                "progress_border": "#c4d3e0",
                "progress_chunk_1": "#1f9ef5",
                "progress_chunk_2": "#33b6ff",
                "plot_bg": "#ffffff",
                "plot_fg": "#203244",
                "axis": "#5b7084",
                "grid_plot": "#dbe5ef",
                "cursor": "#4f7fa5",
                "playhead": "#f1a100",
                "region_fill": "#4da4ff33",
                "region_line": "#3086e8",
                "timecode_bg": "#f3f7fb",
                "timecode_border": "#c8d6e3",
                "timecode_value": "#0e2235",
                "timecode_mini": "#19364f",
                "waveform_line": "#3272de",
                "waveform_line_hi": "#56adff",
                "waveform_fill": "#4f98ff33",
                "waveform_zero": "#c9ddfb",
                "waveform_bg": "#f7fbff",
            }
            return self._apply_interface_palette_transform(base)
        base = {
            "app_bg": "#0b1118",
            "text": "#dfe8f1",
            "topbar_grad_1": "#0f1723",
            "topbar_grad_2": "#162231",
            "topbar_border": "#223243",
            "button_bg": "#17212c",
            "button_hover": "#1b2a3a",
            "button_pressed": "#111a23",
            "button_border": "#2a3a4a",
            "button_checked_bg": "#173b61",
            "button_checked_border": "#56a7ff",
            "path": "#cfe2f5",
            "summary": "#aebfd0",
            "panel_title": "#eff4f9",
            "muted": "#93a9bf",
            "card_bg": "#121b25",
            "card_border": "#223243",
            "editor_bg": "#0e151d",
            "editor_border": "#233446",
            "selection_bg": "#234a7033",
            "alternate_bg": "#111a22",
            "grid": "#223242",
            "header_bg": "#17212b",
            "header_text": "#d2e0ee",
            "header_divider": "#243647",
            "progress_bg": "#0f151c",
            "progress_border": "#27394a",
            "progress_chunk_1": "#258dff",
            "progress_chunk_2": "#40c0ff",
            "plot_bg": "#0a1016",
            "plot_fg": "#cfdae6",
            "axis": "#7f93a5",
            "grid_plot": "#23313f",
            "cursor": "#7fa8cf",
            "playhead": "#f2b23b",
            "region_fill": "#2a8dff40",
            "region_line": "#62b8ff",
            "timecode_bg": "#101821",
            "timecode_border": "#223243",
            "timecode_value": "#f6d25f",
            "timecode_mini": "#d7e4f1",
            "waveform_line": "#56a1ff",
            "waveform_line_hi": "#9bd0ff",
            "waveform_fill": "#4f97ff3f",
            "waveform_zero": "#1f2e46",
            "waveform_bg": "#070d16",
        }
        return self._apply_interface_palette_transform(base)

    def _hex_to_qcolor(self, value: str, fallback: str = "#808080") -> QColor:
        c = QColor(value if value else fallback)
        if not c.isValid():
            c = QColor(fallback)
        return c

    def _qcolor_to_hex(self, c: QColor) -> str:
        return c.name(QColor.NameFormat.HexArgb) if c.alpha() < 255 else c.name(QColor.NameFormat.HexRgb)

    def _mix_colors(self, a: str, b: str, t: float) -> str:
        t = max(0.0, min(1.0, float(t)))
        ca = self._hex_to_qcolor(a)
        cb = self._hex_to_qcolor(b)
        r = int(round(ca.red() * (1.0 - t) + cb.red() * t))
        g = int(round(ca.green() * (1.0 - t) + cb.green() * t))
        b_ = int(round(ca.blue() * (1.0 - t) + cb.blue() * t))
        a_ = int(round(ca.alpha() * (1.0 - t) + cb.alpha() * t))
        return QColor(r, g, b_, a_).name(QColor.NameFormat.HexArgb if a_ < 255 else QColor.NameFormat.HexRgb)

    def _tint_color(self, source_hex: str, tint_hex: str, amount: float, sat_scale: float = 1.0, hue_shift_deg: float = 0.0) -> str:
        c = self._hex_to_qcolor(source_hex)
        t = self._hex_to_qcolor(tint_hex)
        r, g, b = c.redF(), c.greenF(), c.blueF()
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        th, ts, tv = colorsys.rgb_to_hsv(t.redF(), t.greenF(), t.blueF())
        h = (h + (hue_shift_deg / 360.0)) % 1.0
        s = max(0.0, min(1.0, s * max(0.1, sat_scale)))
        base_r, base_g, base_b = colorsys.hsv_to_rgb(h, s, v)
        mix = max(0.0, min(1.0, amount))
        out_r = base_r * (1.0 - mix) + t.redF() * mix
        out_g = base_g * (1.0 - mix) + t.greenF() * mix
        out_b = base_b * (1.0 - mix) + t.blueF() * mix
        out = QColor.fromRgbF(out_r, out_g, out_b, c.alphaF())
        return self._qcolor_to_hex(out)

    def _interface_accent_color(self) -> str:
        palette_map = {
            "blue": "#2f7dff",
            "hawkins": "#2da22d",
            "netflix": "#e50914",
            "lava": "#ff6a1f",
            "coral": "#ff6f61",
            "azure": "#1da1f2",
            "emerald": "#14b86f",
            "crimson": "#c82333",
            "amber": "#ffb000",
            "mint": "#5dd39e",
            "violet": "#8a5cf6",
            "graphite": "#7f8793",
            "slate": "#6b7d94",
            "sand": "#b88a57",
            "ice": "#7dc9ff",
            "mono": "#8f97a1",
            "stone": "#8b8177",
            "fog": "#a8b3bf",
            "pearl": "#d2d7df",
            "carbon": "#4e5966",
        }
        return palette_map.get((self._interface_preset_name or "blue").strip().lower(), "#2f7dff")

    def _apply_interface_palette_transform(self, base: dict[str, str]) -> dict[str, str]:
        out = dict(base)
        accent = self._interface_accent_color()
        tone = max(-1.0, min(1.0, float(self._interface_tone)))
        hue_shift = float(self._interface_hue_shift)
        sat_scale = max(0.2, float(self._interface_sat_scale))
        tint_strength = max(0.0, min(0.85, float(self._interface_tint_strength)))
        tint_opacity = max(0.0, min(1.0, float(getattr(self, "_interface_tint_opacity", 1.0))))

        if tone < 0.0:
            mix_target = "#060a10"
            mix_amt = abs(tone) * 0.45
        else:
            mix_target = "#f2f7fb"
            mix_amt = tone * 0.42

        tint_keys = {
            "topbar_grad_1": 0.22,
            "topbar_grad_2": 0.26,
            "button_bg": 0.16,
            "button_hover": 0.20,
            "button_checked_bg": 0.38,
            "button_checked_border": 0.62,
            "card_bg": 0.14,
            "card_border": 0.20,
            "editor_bg": 0.10,
            "editor_border": 0.18,
            "plot_bg": 0.08,
            "waveform_bg": 0.10,
            "grid_plot": 0.12,
            "axis": 0.10,
            "progress_chunk_1": 0.75,
            "progress_chunk_2": 0.88,
            "cursor": 0.40,
            "waveform_line": 0.65,
            "waveform_line_hi": 0.80,
            "playhead": 0.08,
            "timecode_bg": 0.12,
            "timecode_border": 0.18,
        }

        for key, factor in tint_keys.items():
            if key in out:
                tinted = self._tint_color(
                    out[key],
                    accent,
                    (tint_strength * tint_opacity) * factor,
                    sat_scale=sat_scale,
                    hue_shift_deg=hue_shift,
                )
                out[key] = self._mix_colors(tinted, mix_target, mix_amt)

        # Keep critical text contrast stable, only lightly hue-shift.
        for key in ("text", "panel_title", "muted", "summary", "path", "header_text", "timecode_mini", "timecode_value"):
            if key in out:
                out[key] = self._tint_color(out[key], accent, tint_strength * 0.10, sat_scale=max(0.8, sat_scale * 0.85), hue_shift_deg=hue_shift * 0.4)

        # Keep selection neutral so it does not dominate the chart.
        if self._theme_name == "dark":
            out["region_line"] = "#aeb8c3"
            out["region_fill"] = "#cfd6de1d"
        else:
            out["region_line"] = "#7e8995"
            out["region_fill"] = "#5f6d7a18"

        # Semi-transparent overlays need explicit alpha preservation.
        if "waveform_fill" in out:
            wave_tint = QColor(accent)
            wave_tint.setAlpha(int(round(63 * tint_opacity)))
            out["waveform_fill"] = self._mix_colors(out["waveform_fill"], self._qcolor_to_hex(wave_tint), min(0.65, (tint_strength * tint_opacity) * 0.8))

        return out

    def _apply_theme(self, theme_name: str) -> None:
        self._theme_name = "light" if theme_name == "light" else "dark"
        c = self._theme_palette(self._theme_name)
        self._theme_colors = c
        self._update_theme_toggle_text()

        self.setStyleSheet(
            f"""
            QMainWindow, QWidget {{
                background: {c['app_bg']};
                color: {c['text']};
                font-family: "Exo 2", "Exo2", "Segoe UI Variable", "Segoe UI", sans-serif;
                font-size: 9pt;
            }}
            #TopBar {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {c['topbar_grad_1']}, stop:0.55 {c['topbar_grad_2']}, stop:1 {c['topbar_grad_1']});
                border: 1px solid {c['topbar_border']};
                border-radius: 14px;
            }}
            #TimecodeBar {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {c['timecode_bg']}, stop:1 {c['app_bg']});
                border: 1px solid {c['timecode_border']};
                border-radius: 12px;
            }}
            QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {{
                background: {c['button_bg']};
                border: 1px solid {c['button_border']};
                border-radius: 10px;
                padding: 5px 8px;
            }}
            QPushButton:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
                background: {c['button_hover']};
            }}
            QPushButton:pressed {{
                background: {c['button_pressed']};
            }}
            QPushButton:checked {{
                background: {c['button_checked_bg']};
                border-color: {c['button_checked_border']};
            }}
            QPushButton#AccentButton {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {c['progress_chunk_1']}, stop:1 {c['progress_chunk_2']});
                color: #ffffff;
                border-color: transparent;
                font-weight: 600;
            }}
            QPushButton#AccentButton:hover {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {c['progress_chunk_2']}, stop:1 {c['progress_chunk_1']});
            }}
            QPushButton#AccentButton:pressed {{
                background: {c['progress_chunk_1']};
            }}
            QPushButton[compact="true"] {{
                border-radius: 8px;
                padding: 2px 6px;
                min-height: 20px;
                font-size: 8.4pt;
            }}
            QSlider::groove:horizontal {{
                background: {c['grid']};
                border-radius: 4px;
                height: 8px;
            }}
            QSlider::sub-page:horizontal {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {c['progress_chunk_1']}, stop:1 {c['progress_chunk_2']});
                border-radius: 4px;
            }}
            QSlider::add-page:horizontal {{
                background: {c['grid']};
                border-radius: 4px;
            }}
            QSlider::handle:horizontal {{
                background: {c['button_bg']};
                border: 1px solid {c['button_checked_border']};
                width: 14px;
                margin: -4px 0;
                border-radius: 7px;
            }}
            QWidget#SpectroPanel {{
                background: transparent;
            }}
            QSpinBox[compact="true"], QDoubleSpinBox[compact="true"] {{
                border-radius: 8px;
                padding: 2px 5px;
                min-height: 20px;
                font-size: 8.4pt;
            }}
            QLabel#PathLabel {{
                color: {c['path']};
            }}
            QComboBox#SpectrogramPaletteCombo {{
                min-height: 24px;
                padding-right: 24px;
            }}
            QComboBox#SpectrogramPaletteCombo::drop-down {{
                border: none;
                width: 20px;
                margin-right: 4px;
            }}
            QComboBox#SpectrogramPaletteCombo::down-arrow {{
                width: 8px;
                height: 8px;
            }}
            QComboBox QAbstractItemView {{
                background: {c['editor_bg']};
                border: 1px solid {c['editor_border']};
                border-radius: 10px;
                selection-background-color: {c['selection_bg']};
                color: {c['text']};
            }}
            QLabel#SummaryLabel {{
                color: {c['summary']};
                padding-left: 4px;
            }}
            QLabel#PanelTitle {{
                font-weight: 700;
                color: {c['panel_title']};
            }}
            QLabel#MutedLabel {{
                color: {c['muted']};
            }}
            QLabel#InspectorStamp {{
                color: {c['timecode_mini']};
                font-family: Consolas, "Cascadia Mono", monospace;
                font-size: 8.5pt;
            }}
            QLabel#CompactInfo {{
                color: {c['text']};
                background: {c['button_bg']};
                border: 1px solid {c['button_border']};
                border-radius: 9px;
                padding: 4px 8px;
            }}
            QLabel#CompactInfoMuted {{
                color: {c['muted']};
                background: {c['editor_bg']};
                border: 1px solid {c['editor_border']};
                border-radius: 9px;
                padding: 4px 8px;
            }}
            QLabel#MetricChip {{
                color: {c['panel_title']};
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {c['button_bg']}, stop:1 {c['alternate_bg']});
                border: 1px solid {c['button_border']};
                border-radius: 9px;
                padding: 2px 8px;
                font-size: 8.4pt;
                font-weight: 600;
            }}
            QLabel#TimecodeValue {{
                color: {c['timecode_value']};
                font-family: Consolas, "Cascadia Mono", monospace;
                font-size: 11.5pt;
                font-weight: 700;
                letter-spacing: 0.3px;
            }}
            QLabel#TimecodeMini {{
                color: {c['timecode_mini']};
                font-family: Consolas, "Cascadia Mono", monospace;
                font-size: 8.8pt;
            }}
            QFrame#Card {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {c['card_bg']}, stop:1 {c['editor_bg']});
                border: 1px solid {c['card_border']};
                border-radius: 14px;
            }}
            QTabWidget#InspectorTabs::pane {{
                border: 1px solid {c['card_border']};
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {c['card_bg']}, stop:1 {c['editor_bg']});
                border-radius: 14px;
                top: -1px;
            }}
            QTabBar::tab {{
                background: {c['button_bg']};
                border: 1px solid {c['button_border']};
                border-bottom: none;
                color: {c['muted']};
                padding: 5px 9px;
                margin-right: 4px;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                min-width: 62px;
            }}
            QTabBar::tab:selected {{
                color: {c['panel_title']};
                background: {c['card_bg']};
                border-color: {c['card_border']};
            }}
            QTabBar::tab:hover:!selected {{
                background: {c['button_hover']};
                color: {c['text']};
            }}
            QPlainTextEdit, QTableWidget {{
                background: {c['editor_bg']};
                border: 1px solid {c['editor_border']};
                border-radius: 10px;
                selection-background-color: {c['selection_bg']};
                alternate-background-color: {c['alternate_bg']};
                gridline-color: {c['grid']};
            }}
            QWidget#WaveformPlot, QWidget#SpectroPlot, QWidget#MetricsPlot {{
                border: 1px solid {c['card_border']};
                border-radius: 12px;
                background: {c['plot_bg']};
            }}
            QPlainTextEdit#ReportText {{
                font-family: Consolas, "Cascadia Mono", monospace;
                font-size: 9pt;
            }}
            QPlainTextEdit#NotesText {{
                font-size: 9pt;
            }}
            QHeaderView::section {{
                background: {c['header_bg']};
                color: {c['header_text']};
                border: none;
                border-right: 1px solid {c['header_divider']};
                padding: 6px 8px;
            }}
            QProgressBar {{
                background: {c['progress_bg']};
                border: 1px solid {c['progress_border']};
                border-radius: 8px;
                text-align: center;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {c['progress_chunk_1']}, stop:1 {c['progress_chunk_2']});
                border-radius: 6px;
            }}
            QSplitter::handle {{
                background: transparent;
            }}
            QSplitter::handle:horizontal {{
                width: 8px;
                margin: 3px 0;
                border-radius: 4px;
                background: {c['grid']};
            }}
            QSplitter::handle:vertical {{
                height: 8px;
                margin: 0 3px;
                border-radius: 4px;
                background: {c['grid']};
            }}
            """
        )

        pg.setConfigOption("background", c["plot_bg"])
        pg.setConfigOption("foreground", c["plot_fg"])
        pg.setConfigOption("antialias", True)
        self._refresh_plot_appearance()
        self._restyle_spectrogram_items()

    def _update_theme_toggle_text(self) -> None:
        if getattr(self, "theme_toggle_button", None) is None:
            return
        self.theme_toggle_button.setText("Interface")

    def _refresh_plot_appearance(self) -> None:
        if not hasattr(self, "spectro_plot"):
            return
        c = self._theme_colors or self._theme_palette(self._theme_name)
        axis_pen = pg.mkPen(c["axis"], width=1)
        text_pen = pg.mkPen(c["axis"], width=1)
        title_color = c["panel_title"] if self._theme_name == "light" else "#dce8f7"
        for plot in (self.waveform_plot, self.spectro_plot, self.metrics_plot):
            plot_item = plot.getPlotItem()
            plot_bg = c["waveform_bg"] if plot is self.waveform_plot else c["plot_bg"]
            plot_item.getViewBox().setBackgroundColor(QColor(plot_bg))
            for axis_name in ("left", "bottom", "right", "top"):
                axis = plot_item.getAxis(axis_name)
                axis.setPen(axis_pen)
                axis.setTextPen(text_pen)
                try:
                    axis.setStyle(tickTextOffset=6, autoExpandTextSpace=False)
                except Exception:
                    pass
            if plot is self.waveform_plot:
                plot.showGrid(
                    x=self._show_plot_grids,
                    y=False,
                    alpha=(0.10 if self._theme_name == "dark" else 0.16) if self._show_plot_grids else 0.0,
                )
                plot_item.setTitle(f"<span style='font-weight:600; color:{title_color}; letter-spacing:0.3px'>Waveform</span>")
            elif plot is self.spectro_plot:
                plot.showGrid(
                    x=self._show_plot_grids,
                    y=self._show_plot_grids,
                    alpha=(0.07 if self._theme_name == "dark" else 0.14) if self._show_plot_grids else 0.0,
                )
                plot_item.setTitle(f"<span style='font-weight:600; color:{title_color}; letter-spacing:0.3px'>Spectrogram</span>")
            else:
                plot.showGrid(
                    x=self._show_plot_grids,
                    y=self._show_plot_grids,
                    alpha=(0.09 if self._theme_name == "dark" else 0.15) if self._show_plot_grids else 0.0,
                )
                plot_item.setTitle(f"<span style='font-weight:600; color:{title_color}; letter-spacing:0.3px'>Noise Data</span>")
        self.waveform_pos_curve.setPen(pg.mkPen(c["waveform_line_hi"], width=1.45))
        self.waveform_neg_curve.setPen(pg.mkPen(c["waveform_line"], width=1.25))
        self.waveform_zero_line.setPen(pg.mkPen(c["waveform_zero"], width=1))
        self.waveform_fill_item.setBrush(pg.mkBrush(QColor(c["waveform_fill"])))
        if hasattr(self, "laeq_curve"):
            laeq_color = "#34d07f" if self._theme_name == "dark" else "#148a51"
            la10_color = "#6ab4ff" if self._theme_name == "dark" else "#2b76d6"
            max_line_color = (255, 96, 96, 210) if self._theme_name == "dark" else (210, 50, 50, 210)
            max_dot_color = (255, 96, 96, 155) if self._theme_name == "dark" else (210, 50, 50, 150)
            self.laeq_curve.setPen(pg.mkPen(laeq_color, width=1.8))
            self.la10_curve.setPen(pg.mkPen(la10_color, width=1.55))
            self.la90_curve.setPen(self._make_la90_gradient_pen())
            self.lafmax_curve.setPen(pg.mkPen(*max_line_color, width=1.35))
            if hasattr(self, "lafmax_points"):
                self.lafmax_points.setSymbolBrush(pg.mkBrush(*max_dot_color))
        if hasattr(self, "metrics_legend"):
            try:
                legend_bg = QColor(c["editor_bg"])
                legend_bg.setAlpha(215 if self._theme_name == "dark" else 235)
                self.metrics_legend.setBrush(pg.mkBrush(legend_bg))
                self.metrics_legend.setPen(pg.mkPen(c["card_border"], width=1))
                self.metrics_legend.layout.setHorizontalSpacing(8)
                self.metrics_legend.layout.setVerticalSpacing(2)
                for sample, label in self.metrics_legend.items:
                    try:
                        label.setAttr("color", c["text"])
                    except Exception:
                        pass
            except Exception:
                pass
        # line colors respond to theme
        self.cursor_line_wave.setPen(pg.mkPen(c["cursor"], width=1, style=Qt.PenStyle.DashLine))
        self.cursor_line_top.setPen(pg.mkPen(c["cursor"], width=1, style=Qt.PenStyle.DashLine))
        self.cursor_line_bottom.setPen(pg.mkPen(c["cursor"], width=1, style=Qt.PenStyle.DashLine))
        self.playhead_line_wave.setPen(pg.mkPen(c["playhead"], width=2))
        self.playhead_line_top.setPen(pg.mkPen(c["playhead"], width=2))
        self.playhead_line_bottom.setPen(pg.mkPen(c["playhead"], width=2))
        self._style_selection_regions()
        self._style_buffer_regions()
        if hasattr(self, "level_meter"):
            self.level_meter.set_theme_colors(
                c.get("editor_bg", c["app_bg"]),
                c.get("card_border", c["grid"]),
                c.get("progress_chunk_1", "#258dff"),
                c.get("progress_chunk_2", "#40c0ff"),
            )
        self._update_spectrogram_color_key()

    def _style_selection_regions(self) -> None:
        c = self._theme_colors or self._theme_palette(self._theme_name)
        line_pen = pg.mkPen(c["region_line"], width=1.1, style=Qt.PenStyle.SolidLine)
        hover_pen = pg.mkPen(c["region_line"], width=1.6, style=Qt.PenStyle.SolidLine)
        brush_col = QColor(c["region_fill"])
        hover_col = QColor(brush_col)
        hover_col.setAlpha(min(255, int(brush_col.alpha() * 1.65) + 6))
        brush = pg.mkBrush(brush_col)
        hover_brush = pg.mkBrush(hover_col)
        for region in (self.selection_region_wave, self.selection_region_top, self.selection_region_bottom):
            region.setBrush(brush)
            region.setHoverBrush(hover_brush)
            for line in region.lines:
                line.setPen(line_pen)
                line.setHoverPen(hover_pen)

    def _style_buffer_regions(self) -> None:
        if not hasattr(self, "buffer_region_wave"):
            return
        c = self._theme_colors or self._theme_palette(self._theme_name)
        fill = QColor(c.get("progress_chunk_2", "#40c0ff"))
        fill.setAlpha(28 if self._theme_name == "dark" else 22)
        line = QColor(c.get("progress_chunk_2", "#40c0ff"))
        line.setAlpha(90 if self._theme_name == "dark" else 110)
        for region in (self.buffer_region_wave, self.buffer_region_top, self.buffer_region_bottom):
            try:
                region.setBrush(pg.mkBrush(fill))
                region.setHoverBrush(pg.mkBrush(fill))
                for edge in region.lines:
                    edge.setPen(pg.mkPen(line, width=1))
                    edge.setHoverPen(pg.mkPen(line, width=1))
                    edge.setMovable(False)
            except Exception:
                pass

    def _refresh_interface_slider_labels(self) -> None:
        if not hasattr(self, "interface_tone_value"):
            return
        self.interface_tone_value.setText(f"{int(round(self._interface_tone * 100.0)):+d}")
        self.interface_hue_value.setText(f"{int(round(self._interface_hue_shift)):+d}°")
        self.interface_sat_value.setText(f"{int(round(self._interface_sat_scale * 100.0))}%")
        self.interface_tint_value.setText(f"{int(round(self._interface_tint_strength * 100.0))}%")
        if hasattr(self, "interface_opacity_value"):
            self.interface_opacity_value.setText(f"{int(round(self._interface_tint_opacity * 100.0))}%")

    @Slot(str)
    def _on_interface_preset_changed(self, name: str) -> None:
        self._interface_preset_name = (name or "Blue").strip() or "Blue"
        self._apply_theme(self._theme_name)
        self._set_quick_status(f"Interface preset: {self._interface_preset_name}")

    @Slot()
    def _on_interface_slider_changed(self) -> None:
        if hasattr(self, "interface_tone_slider"):
            self._interface_tone = float(self.interface_tone_slider.value()) / 100.0
        if hasattr(self, "interface_hue_slider"):
            self._interface_hue_shift = float(self.interface_hue_slider.value())
        if hasattr(self, "interface_sat_slider"):
            self._interface_sat_scale = max(0.2, float(self.interface_sat_slider.value()) / 100.0)
        if hasattr(self, "interface_tint_slider"):
            self._interface_tint_strength = max(0.0, min(1.0, float(self.interface_tint_slider.value()) / 100.0))
        if hasattr(self, "interface_opacity_slider"):
            self._interface_tint_opacity = max(0.0, min(1.0, float(self.interface_opacity_slider.value()) / 100.0))
        self._refresh_interface_slider_labels()
        self._apply_theme(self._theme_name)

    @Slot()
    def _reset_interface_customization(self) -> None:
        self._interface_tone = 0.10
        self._interface_hue_shift = 0.0
        self._interface_sat_scale = 1.0
        self._interface_tint_strength = 0.10
        self._interface_tint_opacity = 1.0
        if hasattr(self, "interface_tone_slider"):
            self.interface_tone_slider.setValue(10)
            self.interface_hue_slider.setValue(0)
            self.interface_sat_slider.setValue(100)
            self.interface_tint_slider.setValue(10)
            self.interface_opacity_slider.setValue(100)
        self._refresh_interface_slider_labels()
        self._apply_theme(self._theme_name)
        self._set_quick_status("Interface customization reset")

    def _make_spectrogram_lut(self, palette_name: str, light: bool) -> np.ndarray:
        palette_key = (palette_name or "").strip().lower()
        positions: np.ndarray
        colors: np.ndarray

        if palette_key == "teal":
            if light:
                positions = np.array([0.0, 0.18, 0.42, 0.68, 0.88, 1.0], dtype=float)
                colors = np.array(
                    [
                        [245, 252, 252, 255],
                        [205, 239, 242, 255],
                        [142, 220, 230, 255],
                        [75, 188, 208, 255],
                        [39, 143, 181, 255],
                        [20, 94, 145, 255],
                    ],
                    dtype=np.ubyte,
                )
            else:
                positions = np.array([0.0, 0.10, 0.24, 0.44, 0.64, 0.82, 1.0], dtype=float)
                colors = np.array(
                    [
                        [2, 10, 15, 255],
                        [4, 26, 35, 255],
                        [8, 49, 64, 255],
                        [15, 87, 109, 255],
                        [34, 144, 169, 255],
                        [97, 209, 225, 255],
                        [214, 249, 255, 255],
                    ],
                    dtype=np.ubyte,
                )
        elif palette_key == "heat":
            if light:
                positions = np.array([0.0, 0.18, 0.40, 0.6, 0.78, 0.9, 1.0], dtype=float)
                colors = np.array(
                    [
                        [248, 250, 255, 255],
                        [187, 221, 255, 255],
                        [109, 204, 180, 255],
                        [248, 220, 83, 255],
                        [247, 146, 55, 255],
                        [230, 72, 52, 255],
                        [165, 16, 36, 255],
                    ],
                    dtype=np.ubyte,
                )
            else:
                positions = np.array([0.0, 0.07, 0.19, 0.36, 0.56, 0.74, 0.88, 1.0], dtype=float)
                colors = np.array(
                    [
                        [4, 6, 14, 255],
                        [15, 32, 79, 255],
                        [25, 86, 118, 255],
                        [24, 139, 116, 255],
                        [197, 185, 52, 255],
                        [242, 128, 41, 255],
                        [220, 52, 43, 255],
                        [255, 226, 197, 255],
                    ],
                    dtype=np.ubyte,
                )
        elif palette_key == "rainbow rgb":
            if light:
                positions = np.array([0.0, 0.15, 0.32, 0.5, 0.68, 0.84, 1.0], dtype=float)
                colors = np.array(
                    [
                        [250, 250, 252, 255],
                        [170, 204, 255, 255],
                        [97, 228, 228, 255],
                        [110, 227, 122, 255],
                        [251, 229, 90, 255],
                        [255, 145, 64, 255],
                        [242, 72, 104, 255],
                    ],
                    dtype=np.ubyte,
                )
            else:
                positions = np.array([0.0, 0.08, 0.2, 0.36, 0.52, 0.68, 0.84, 1.0], dtype=float)
                colors = np.array(
                    [
                        [2, 6, 16, 255],
                        [14, 38, 102, 255],
                        [14, 97, 176, 255],
                        [20, 176, 178, 255],
                        [39, 189, 85, 255],
                        [234, 214, 72, 255],
                        [255, 118, 53, 255],
                        [255, 220, 240, 255],
                    ],
                    dtype=np.ubyte,
                )
        elif palette_key == "blue ice":
            if light:
                positions = np.array([0.0, 0.22, 0.46, 0.68, 0.86, 1.0], dtype=float)
                colors = np.array(
                    [
                        [246, 250, 255, 255],
                        [218, 236, 255, 255],
                        [171, 213, 253, 255],
                        [110, 180, 245, 255],
                        [74, 140, 221, 255],
                        [35, 84, 178, 255],
                    ],
                    dtype=np.ubyte,
                )
            else:
                positions = np.array([0.0, 0.08, 0.2, 0.38, 0.58, 0.78, 1.0], dtype=float)
                colors = np.array(
                    [
                        [3, 6, 15, 255],
                        [7, 17, 36, 255],
                        [12, 31, 72, 255],
                        [22, 61, 126, 255],
                        [51, 111, 190, 255],
                        [114, 186, 244, 255],
                        [225, 247, 255, 255],
                    ],
                    dtype=np.ubyte,
                )
        elif palette_key == "rx purple":
            if light:
                positions = np.array([0.0, 0.16, 0.34, 0.56, 0.76, 0.9, 1.0], dtype=float)
                colors = np.array(
                    [
                        [250, 248, 253, 255],
                        [232, 222, 250, 255],
                        [196, 171, 243, 255],
                        [157, 118, 228, 255],
                        [190, 132, 238, 255],
                        [227, 183, 250, 255],
                        [255, 244, 255, 255],
                    ],
                    dtype=np.ubyte,
                )
            else:
                positions = np.array([0.0, 0.08, 0.2, 0.38, 0.58, 0.76, 0.9, 1.0], dtype=float)
                colors = np.array(
                    [
                        [4, 2, 9, 255],
                        [10, 5, 22, 255],
                        [24, 10, 58, 255],
                        [52, 26, 120, 255],
                        [102, 60, 186, 255],
                        [156, 107, 224, 255],
                        [212, 163, 246, 255],
                        [255, 240, 255, 255],
                    ],
                    dtype=np.ubyte,
                )
        else:  # Blue (default)
            if light:
                positions = np.array([0.0, 0.16, 0.34, 0.56, 0.76, 0.9, 1.0], dtype=float)
                colors = np.array(
                    [
                        [247, 249, 255, 255],
                        [224, 235, 255, 255],
                        [178, 205, 250, 255],
                        [108, 153, 236, 255],
                        [112, 103, 233, 255],
                        [165, 156, 248, 255],
                        [239, 244, 255, 255],
                    ],
                    dtype=np.ubyte,
                )
            else:
                positions = np.array([0.0, 0.06, 0.16, 0.3, 0.48, 0.66, 0.82, 0.93, 1.0], dtype=float)
                colors = np.array(
                    [
                        [2, 4, 10, 255],
                        [4, 10, 24, 255],
                        [6, 20, 51, 255],
                        [11, 39, 96, 255],
                        [18, 79, 164, 255],
                        [42, 118, 223, 255],
                        [102, 117, 255, 255],
                        [169, 163, 255, 255],
                        [235, 244, 255, 255],
                    ],
                    dtype=np.ubyte,
                )

        cmap = pg.ColorMap(positions, colors)
        return cmap.getLookupTable(0.0, 1.0, 256)

    def _make_la90_gradient_pen(self) -> QPen:
        gradient = QLinearGradient(0.0, 0.0, 1.0, 0.0)
        gradient.setCoordinateMode(QGradient.CoordinateMode.ObjectBoundingMode)
        if self._theme_name == "dark":
            gradient.setColorAt(0.0, QColor("#54dfff"))
            gradient.setColorAt(0.45, QColor("#7ff6ff"))
            gradient.setColorAt(1.0, QColor("#3fb6ff"))
        else:
            gradient.setColorAt(0.0, QColor("#0aa9da"))
            gradient.setColorAt(0.45, QColor("#14c7e8"))
            gradient.setColorAt(1.0, QColor("#1986d8"))
        pen = QPen(QBrush(gradient), 1.8)
        return pen

    def _restyle_spectrogram_items(self) -> None:
        self._spectro_lut_dark = self._make_spectrogram_lut(self._spectrogram_palette_name, light=False)
        self._spectro_lut_light = self._make_spectrogram_lut(self._spectrogram_palette_name, light=True)
        self._spectro_lut = self._spectro_lut_dark if self._theme_name == "dark" else self._spectro_lut_light
        current_levels = self._spectrogram_visible_levels or (self.dataset.spectrogram_levels if self.dataset else None)
        for item in [*getattr(self, "_spectrogram_items", []), *getattr(self, "_spectrogram_detail_items", [])]:
            try:
                item.setLookupTable(self._spectro_lut)
                if current_levels is not None:
                    item.setLevels(current_levels)
            except Exception:
                pass
        self._update_spectrogram_color_key()
        self._refresh_spectrogram_settings_label()

    @Slot(str)
    def _on_spectrogram_palette_changed(self, palette_name: str) -> None:
        self._spectrogram_palette_name = palette_name or "Blue"
        self._restyle_spectrogram_items()

    @Slot(str)
    def _on_spectrogram_scale_mode_changed(self, mode_name: str) -> None:
        mode = (mode_name or "Extended Log").strip() or "Extended Log"
        self._spectrogram_freq_scale_mode = mode
        if self.dataset is not None:
            self._render_spectrogram(self.dataset)
            self._apply_navigation_limits(self.dataset)
            self._refresh_plot_appearance()
        self._set_quick_status(f"Spectrogram scale: {mode}")

    def _refresh_spectrogram_settings_label(self) -> None:
        if not hasattr(self, "spectrogram_settings_label"):
            return
        level_text = ""
        if self._spectrogram_visible_levels is not None:
            lo, hi = self._spectrogram_visible_levels
            level_text = f" | clamp {lo:.0f}..{hi:.0f} dB"
        self.spectrogram_settings_label.setText(
            "Spectrogram: overview FFT 2048 / async adaptive detail + interpolation / "
            f"{self._spectrogram_palette_name} / {self._spectrogram_freq_scale_mode} / auto clamp{level_text}"
        )

    def _update_spectrogram_color_key(self) -> None:
        if hasattr(self, "spectrogram_color_key"):
            self.spectrogram_color_key.set_state(
                self._spectro_lut,
                self._spectrogram_visible_levels,
                dark=(self._theme_name == "dark"),
            )

    def _connect_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self._toggle_play_pause_from_shortcut)
        QShortcut(QKeySequence("I"), self, activated=self._mark_selection_in)
        QShortcut(QKeySequence("O"), self, activated=self._mark_selection_out)
        QShortcut(QKeySequence("L"), self, activated=lambda: self.loop_button.setChecked(not self.loop_button.isChecked()))
        QShortcut(QKeySequence("F"), self, activated=self._fit_full_view)
        QShortcut(QKeySequence("Shift+Z"), self, activated=self._zoom_to_selection)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self._nudge_playhead(-1.0))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self._nudge_playhead(+1.0))
        QShortcut(QKeySequence("Shift+Left"), self, activated=lambda: self._nudge_playhead(-10.0))
        QShortcut(QKeySequence("Shift+Right"), self, activated=lambda: self._nudge_playhead(+10.0))
        QShortcut(QKeySequence("["), self, activated=lambda: self._jump_audio_interval(-1))
        QShortcut(QKeySequence("]"), self, activated=lambda: self._jump_audio_interval(+1))
        QShortcut(QKeySequence("Shift+["), self, activated=lambda: self._jump_anomaly_row(-1))
        QShortcut(QKeySequence("Shift+]"), self, activated=lambda: self._jump_anomaly_row(+1))
        QShortcut(QKeySequence("S"), self, activated=self._snap_selection_to_intervals)
        QShortcut(QKeySequence("Alt+C"), self, activated=self._copy_cursor_info)
        QShortcut(QKeySequence("Alt+Shift+C"), self, activated=self._copy_selection_summary)
        QShortcut(QKeySequence("Alt+P"), self, activated=self._copy_preset_summary)
        QShortcut(QKeySequence("Alt+T"), self, activated=self._apply_survey_trim_from_selection)
        QShortcut(QKeySequence("Alt+Shift+T"), self, activated=self._clear_survey_trim)
        QShortcut(QKeySequence("Alt+1"), self, activated=lambda: self._set_selection_preset(30.0))
        QShortcut(QKeySequence("Alt+2"), self, activated=lambda: self._set_selection_preset(60.0))
        QShortcut(QKeySequence("Alt+5"), self, activated=lambda: self._set_selection_preset(300.0))

    def _night_event_threshold_db(self) -> float:
        if hasattr(self, "night_threshold_spin"):
            try:
                return float(self.night_threshold_spin.value())
            except Exception:
                pass
        return 80.0

    def _night_nth_rank(self) -> int:
        if hasattr(self, "night_nth_spin"):
            try:
                return max(1, int(self.night_nth_spin.value()))
            except Exception:
                pass
        return 11

    @Slot()
    def _on_night_summary_controls_changed(self) -> None:
        self._update_selection_summary()
        self._run_day_night_presets()
        thr = self._night_event_threshold_db()
        nth = self._night_nth_rank()
        self._set_quick_status(f"Night preset: >{thr:.1f} dB, {nth}th highest")

    def _set_series_visible(self, series: str, visible: bool) -> None:
        mapping = {
            "laeq": [getattr(self, "laeq_curve", None)],
            "la10": [getattr(self, "la10_curve", None)],
            "la90": [getattr(self, "la90_curve", None)],
            "lafmax": [getattr(self, "lafmax_curve", None), getattr(self, "lafmax_points", None)],
        }
        for item in mapping.get(series, []):
            if item is None:
                continue
            try:
                item.setVisible(bool(visible))
            except Exception:
                pass

    @Slot(bool)
    def _set_plot_grids_enabled(self, checked: bool) -> None:
        self._show_plot_grids = bool(checked)
        self._refresh_plot_appearance()
        self._set_quick_status("Grid on" if checked else "Grid off")

    @Slot(bool)
    def _set_follow_playhead(self, checked: bool) -> None:
        self._follow_playhead = bool(checked)
        if hasattr(self, "follow_mode_combo") and checked and self.follow_mode_combo.currentText() == "Off":
            self.follow_mode_combo.setCurrentText("Center Slide")
        self._set_quick_status("Follow playhead on" if checked else "Follow playhead off")

    @Slot(str)
    def _on_follow_mode_changed(self, mode_text: str) -> None:
        mode = (mode_text or "Center Slide").strip() or "Center Slide"
        self._follow_mode = mode
        if mode == "Off":
            if hasattr(self, "follow_playhead_button") and self.follow_playhead_button.isChecked():
                self.follow_playhead_button.blockSignals(True)
                self.follow_playhead_button.setChecked(False)
                self.follow_playhead_button.blockSignals(False)
            self._follow_playhead = False
        else:
            if hasattr(self, "follow_playhead_button") and not self.follow_playhead_button.isChecked():
                self.follow_playhead_button.blockSignals(True)
                self.follow_playhead_button.setChecked(True)
                self.follow_playhead_button.blockSignals(False)
            self._follow_playhead = True
        self._set_quick_status(f"Follow mode: {mode}")

    def _set_quick_status(self, text: str) -> None:
        if hasattr(self, "quick_status_label"):
            self.quick_status_label.setText(text)

    def _set_detail_compute_status(self, text: str) -> None:
        if hasattr(self, "detail_compute_label"):
            self.detail_compute_label.setText(f"Detail: {text}")

    @Slot(int)
    def _on_volume_slider_changed(self, value: int) -> None:
        if not hasattr(self, "player"):
            return
        try:
            self.player.set_volume(float(value) / 100.0)
        except Exception:
            pass

    @Slot(bool)
    def _on_mute_toggled(self, checked: bool) -> None:
        if not hasattr(self, "player"):
            return
        try:
            self.player.set_muted(bool(checked))
        except Exception:
            pass

    @Slot(float)
    def _on_player_volume_changed(self, volume: float) -> None:
        if not hasattr(self, "volume_slider"):
            return
        v = max(0, min(100, int(round(float(volume) * 100.0))))
        if self.volume_slider.value() == v:
            return
        self.volume_slider.blockSignals(True)
        self.volume_slider.setValue(v)
        self.volume_slider.blockSignals(False)

    @Slot(bool)
    def _on_player_muted_changed(self, muted: bool) -> None:
        if hasattr(self, "mute_button") and self.mute_button.isChecked() != bool(muted):
            self.mute_button.blockSignals(True)
            self.mute_button.setChecked(bool(muted))
            self.mute_button.blockSignals(False)
        if hasattr(self, "mute_button"):
            self.mute_button.setText("Muted" if muted else "Mute")

    def _estimate_audio_level_at_ts(self, ts: float | None) -> float:
        dataset = self.dataset
        if dataset is None or ts is None or not getattr(dataset, "waveform_tiles", None):
            return 0.0
        t = float(ts)
        for tile in dataset.waveform_tiles:
            if t < tile.x_start_ts or t > tile.x_end_ts:
                continue
            y_max = np.asarray(tile.y_max, dtype=float)
            y_min = np.asarray(tile.y_min, dtype=float)
            n = int(min(y_max.size, y_min.size))
            if n <= 0:
                return 0.0
            span = max(1e-6, float(tile.x_end_ts - tile.x_start_ts))
            frac = max(0.0, min(0.999999, (t - float(tile.x_start_ts)) / span))
            idx = max(0, min(n - 1, int(frac * n)))
            amp = max(abs(float(y_max[idx])), abs(float(y_min[idx])))
            # Perceptual-ish meter response.
            return max(0.0, min(1.0, float(np.power(amp, 0.55))))
        return 0.0

    def _set_audio_level_target(self, level: float) -> None:
        self._audio_level_target = max(0.0, min(1.0, float(level)))
        if not hasattr(self, "level_meter"):
            return
        if not self._level_meter_timer.isActive():
            self._level_meter_timer.start()

    def _tick_audio_level_meter(self) -> None:
        if not hasattr(self, "level_meter"):
            self._level_meter_timer.stop()
            return
        target = float(self._audio_level_target)
        current = float(self._audio_level_display)
        if target > current:
            current = current + (target - current) * 0.42
        else:
            current = current * 0.90 + target * 0.10
            if target < 0.01:
                current *= 0.92
        self._audio_level_display = max(0.0, min(1.0, current))
        self.level_meter.set_level(self._audio_level_display)
        if abs(self._audio_level_display - target) < 0.003 and target < 0.005:
            self._audio_level_display = 0.0
            self.level_meter.set_level(0.0)
            self._level_meter_timer.stop()

    def _maybe_follow_playhead(self, ts: float) -> None:
        if not self._follow_playhead or self.dataset is None:
            return
        if not self.player.is_playing():
            return
        try:
            x0, x1 = [float(v) for v in self.waveform_plot.viewRange()[0]]
        except Exception:
            return
        span = max(1.0, x1 - x0)
        mode = (self._follow_mode or "Center Slide").strip().lower()
        if mode in {"center", "center slide"}:
            center = x0 + 0.5 * span
            # Center-slide feel: once playhead drifts off the mid-band, ease the viewport to recenter.
            if abs(ts - center) > (span * 0.04):
                self._animate_xrange_to(ts - span * 0.5, ts + span * 0.5)
            return
        # Sweep/Catch-up mode: keep the screen mostly static, then sweep forward near the edge.
        if ts > x1 - 0.12 * span:
            target_x0 = ts - span * 0.45
            target_x1 = target_x0 + span
            self._animate_xrange_to(target_x0, target_x1)
        elif ts < x0 + 0.08 * span:
            target_x0 = ts - span * 0.20
            target_x1 = target_x0 + span
            self._animate_xrange_to(target_x0, target_x1)

    def _animate_xrange_to(self, x0: float, x1: float) -> None:
        if self.dataset is None:
            return
        span = max(0.5, float(x1 - x0))
        ds0 = float(self.dataset.start_ts)
        ds1 = float(self.dataset.end_ts)
        if span > (ds1 - ds0):
            x0, x1 = ds0, ds1
        else:
            if x0 < ds0:
                x1 += (ds0 - x0)
                x0 = ds0
            if x1 > ds1:
                x0 -= (x1 - ds1)
                x1 = ds1
        self._viewport_target_xrange = (float(x0), float(x1))
        if not self._viewport_anim_timer.isActive():
            self._viewport_anim_timer.start()

    def _tick_viewport_animation(self) -> None:
        target = self._viewport_target_xrange
        if target is None:
            self._viewport_anim_timer.stop()
            return
        try:
            cur0, cur1 = [float(v) for v in self.waveform_plot.viewRange()[0]]
        except Exception:
            self._viewport_anim_timer.stop()
            return
        tx0, tx1 = target
        alpha = 0.26
        n0 = cur0 + (tx0 - cur0) * alpha
        n1 = cur1 + (tx1 - cur1) * alpha
        done = abs(tx0 - n0) < 0.005 and abs(tx1 - n1) < 0.005
        self.waveform_plot.setXRange(tx0 if done else n0, tx1 if done else n1, padding=0.0)
        if done:
            self._viewport_target_xrange = None
            self._viewport_anim_timer.stop()

    def _update_visible_span_label(self) -> None:
        if self.dataset is None or not hasattr(self, "visible_span_label"):
            return
        try:
            x0, x1 = [float(v) for v in self.waveform_plot.viewRange()[0]]
        except Exception:
            return
        x0 = max(self.dataset.start_ts, min(x0, self.dataset.end_ts))
        x1 = max(self.dataset.start_ts, min(x1, self.dataset.end_ts))
        span = max(0.0, x1 - x0)
        self.visible_span_label.setText(f"View: {self._format_duration(span)}")

    def _nudge_playhead(self, delta_s: float) -> None:
        if self.dataset is None:
            return
        ts = self._playhead_ts or self._hover_ts or self.dataset.start_ts
        ts = max(self.dataset.start_ts, min(self.dataset.end_ts, ts + float(delta_s)))
        self._set_playhead_ts(ts)
        self.player.seek_to_ts(ts, auto_play=False)

    def _jump_audio_interval(self, step: int) -> None:
        dataset = self.dataset
        if dataset is None or not dataset.records:
            return
        ts = self._playhead_ts or self._hover_ts or dataset.start_ts
        idx = dataset.nearest_interval_index(ts)
        if idx is None:
            return
        start_idx = idx + (1 if step > 0 else -1)
        next_idx = dataset.next_audio_interval_index(start_idx, step=(1 if step > 0 else -1))
        if next_idx is None:
            self._set_quick_status("No more audio intervals")
            return
        self._jump_to_record_index(next_idx, auto_play=False)
        self._set_quick_status(f"Jumped to audio interval {next_idx + 1}")

    def _selected_anomaly_row(self) -> int | None:
        rows = self.anomaly_table.selectionModel().selectedRows() if hasattr(self, "anomaly_table") else []
        if rows:
            return int(rows[0].row())
        return None

    def _jump_anomaly_row(self, step: int) -> None:
        if not hasattr(self, "anomaly_table") or self.anomaly_table.rowCount() == 0:
            return
        row = self._selected_anomaly_row()
        if row is None:
            row = 0 if step >= 0 else self.anomaly_table.rowCount() - 1
        else:
            row = max(0, min(self.anomaly_table.rowCount() - 1, row + (1 if step > 0 else -1)))
        self.anomaly_table.selectRow(row)
        self._on_anomaly_double_clicked(row, 0)
        self._set_quick_status(f"Anomaly row {row + 1}/{self.anomaly_table.rowCount()}")

    def _jump_to_record_index(self, rec_idx: int, auto_play: bool = False) -> None:
        dataset = self.dataset
        if dataset is None or not (0 <= rec_idx < len(dataset.records)):
            return
        rec = dataset.records[rec_idx]
        self._set_playhead_ts(rec.start_ts)
        self.player.seek_to_ts(rec.start_ts, auto_play=auto_play)
        self._center_on_time(rec.start_ts, window_seconds=1800.0)

    def _set_selection_preset(self, duration_s: float) -> None:
        if self.dataset is None:
            return
        anchor = self._playhead_ts or self._hover_ts or self.dataset.start_ts
        self._set_selection_region(anchor, min(self.dataset.end_ts, anchor + float(duration_s)))
        self._set_quick_status(f"Selection preset {self._format_duration(duration_s)}")

    def _snap_selection_to_intervals(self) -> None:
        dataset = self.dataset
        if dataset is None or not self._selection_visible:
            return
        start_ts, end_ts = self._get_selection_region()
        start_idx = dataset.nearest_interval_index(start_ts)
        end_idx = dataset.nearest_interval_index(end_ts)
        if start_idx is None or end_idx is None:
            return
        if start_idx > end_idx:
            start_idx, end_idx = end_idx, start_idx
        start_snap = dataset.records[start_idx].start_ts
        end_snap = dataset.records[end_idx].end_ts
        self._set_selection_region(start_snap, end_snap)
        self._set_quick_status("Selection snapped to interval boundaries")

    def _copy_to_clipboard(self, text: str, status_text: str) -> None:
        if not text:
            return
        app = QApplication.instance()
        if app is None:
            return
        app.clipboard().setText(text)
        self._set_quick_status(status_text)

    def _copy_cursor_info(self) -> None:
        text = self._last_cursor_summary_text.strip()
        if not text:
            if hasattr(self, "cursor_time_label"):
                text = "\n".join(
                    [
                        self.cursor_time_label.text().strip(),
                        self.cursor_metric_laeq.text().strip(),
                        self.cursor_metric_lafmax.text().strip(),
                        self.cursor_metric_la10.text().strip(),
                        self.cursor_metric_la90.text().strip(),
                        self.cursor_metric_delta.text().strip(),
                        self.cursor_file_label.text().strip(),
                        self.cursor_audio_label.text().strip(),
                    ]
                )
        self._copy_to_clipboard(text, "Copied cursor info")

    def _copy_selection_summary(self) -> None:
        text = self.selection_summary_text.toPlainText().strip() if hasattr(self, "selection_summary_text") else ""
        self._copy_to_clipboard(text, "Copied selection summary")

    def _copy_preset_summary(self) -> None:
        text = self.preset_summary_text.toPlainText().strip() if hasattr(self, "preset_summary_text") else ""
        self._copy_to_clipboard(text, "Copied preset summary")

    def _update_trim_status_label(self) -> None:
        if not hasattr(self, "trim_status_label"):
            return
        full = self._full_dataset
        active = self.dataset
        if full is None or active is None:
            self.trim_status_label.setText("Survey Trim: --")
            return
        if self._survey_trim_bounds is None:
            self.trim_status_label.setText(f"Survey Trim: Full dataset ({len(active.records)} intervals)")
            return
        start_ts, end_ts = self._survey_trim_bounds
        self.trim_status_label.setText(
            f"Survey Trim: {self._format_abs_ts(start_ts)} -> {self._format_abs_ts(end_ts)} ({len(active.records)} intervals)"
        )

    def _build_trimmed_dataset_view(self, source: KitDataset, start_ts: float, end_ts: float) -> KitDataset | None:
        if end_ts < start_ts:
            start_ts, end_ts = end_ts, start_ts
        records = [rec for rec in source.records if (rec.end_ts > start_ts and rec.start_ts < end_ts)]
        if not records:
            return None
        spectrogram_tiles = [
            tile for tile in source.spectrogram_tiles if (tile.x_end_ts > start_ts and tile.x_start_ts < end_ts)
        ]
        waveform_tiles = [
            tile for tile in source.waveform_tiles if (tile.x_end_ts > start_ts and tile.x_start_ts < end_ts)
        ]
        notes = list(source.notes)
        notes.append(
            f"Survey trim applied (non-destructive UI filter): {datetime.fromtimestamp(start_ts):%Y-%m-%d %H:%M:%S} -> "
            f"{datetime.fromtimestamp(end_ts):%Y-%m-%d %H:%M:%S}"
        )
        return KitDataset(
            kit_path=source.kit_path,
            records=records,
            la90_label=source.la90_label,
            freq_axis_hz=source.freq_axis_hz,
            spectrogram_tiles=spectrogram_tiles,
            waveform_tiles=waveform_tiles,
            spectrogram_levels=source.spectrogram_levels,
            notes=notes,
        )

    def _reapply_dataset_view(self) -> None:
        full = self._full_dataset
        if full is None:
            return
        target = full
        if self._survey_trim_bounds is not None:
            st, en = self._survey_trim_bounds
            trimmed = self._build_trimmed_dataset_view(full, st, en)
            if trimmed is not None:
                target = trimmed
            else:
                self._set_quick_status("Trim window contains no intervals")
                return
        self.dataset = target
        self.player.set_dataset(target)
        self._render_dataset(target)
        self._update_trim_status_label()

    def _apply_survey_trim_from_selection(self) -> None:
        if self._full_dataset is None:
            return
        if not self._selection_visible:
            self._set_quick_status("Create a selection first, then use Trim = Sel")
            return
        start_ts, end_ts = self._get_selection_region()
        self._survey_trim_bounds = (float(start_ts), float(end_ts))
        self._reapply_dataset_view()
        self._set_quick_status("Applied non-destructive survey trim from selection")

    def _clear_survey_trim(self) -> None:
        if self._full_dataset is None:
            return
        self._survey_trim_bounds = None
        self._reapply_dataset_view()
        self._set_quick_status("Cleared survey trim")

    def _export_anomalies_csv(self) -> None:
        if not hasattr(self, "anomaly_table") or self.anomaly_table.rowCount() == 0:
            self._set_quick_status("No anomalies to export")
            return
        start_dir = str(self.dataset.kit_path) if self.dataset is not None else str(Path.cwd())
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "Export Anomalies CSV",
            str(Path(start_dir) / "anomalies.csv"),
            "CSV files (*.csv)",
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            headers = [
                self.anomaly_table.horizontalHeaderItem(c).text()
                for c in range(self.anomaly_table.columnCount())
            ]
            w.writerow(headers)
            for r in range(self.anomaly_table.rowCount()):
                row = []
                for c in range(self.anomaly_table.columnCount()):
                    item = self.anomaly_table.item(r, c)
                    row.append("" if item is None else item.text())
                w.writerow(row)
        self._set_quick_status(f"Exported anomalies CSV: {Path(path).name}")

    def _choose_kit_folder(self) -> None:
        start_dir = str(Path.cwd())
        folder = QFileDialog.getExistingDirectory(self, "Select Nor140 Kit Folder", start_dir)
        if folder:
            self.load_kit_folder(folder)

    def _reload_current_kit(self) -> None:
        if self.dataset is None:
            self._choose_kit_folder()
            return
        self.load_kit_folder(self.dataset.kit_path)

    def _toggle_play_pause_from_shortcut(self) -> None:
        if self.player.is_playing():
            self.player.pause()
            return
        self._play_from_playhead()

    def _play_from_playhead(self) -> None:
        if self.dataset is None:
            return
        if self._selection_visible and self.loop_button.isChecked():
            start_ts, end_ts = self._get_selection_region()
            target_ts = self._playhead_ts or self._hover_ts or start_ts
            if target_ts < start_ts or target_ts > end_ts:
                target_ts = start_ts
            self.player.seek_to_ts(target_ts, auto_play=True)
            return
        if self.player.has_media_loaded():
            self.player.play()
            return
        target_ts = self._playhead_ts or self._hover_ts or self.dataset.start_ts
        self.player.seek_to_ts(target_ts, auto_play=True)

    def _play_selection(self) -> None:
        if self.dataset is None:
            return
        if not self._selection_visible:
            anchor = self._playhead_ts or self._hover_ts or self.dataset.start_ts
            self._set_selection_region(anchor, min(anchor + 30.0, self.dataset.end_ts))
        start_ts, _end_ts = self._get_selection_region()
        self._set_playhead_ts(start_ts)
        self.player.seek_to_ts(start_ts, auto_play=True)

    def _zoom_to_selection(self) -> None:
        if self.dataset is None or not self._selection_visible:
            return
        start_ts, end_ts = self._get_selection_region()
        span = max(0.25, end_ts - start_ts)
        pad = min(span * 0.08, max(1.0, span))
        self._animate_xrange_to(start_ts - pad, end_ts + pad)

    def _fit_full_view(self) -> None:
        if self.dataset is None:
            return
        self._animate_xrange_to(self.dataset.start_ts, self.dataset.end_ts)

    @Slot(object, object)
    def _on_visible_xrange_changed(self, *_args) -> None:
        self._update_visible_span_label()
        self._schedule_spectrogram_refresh()

    def _schedule_spectrogram_refresh(self) -> None:
        if self.dataset is None:
            return
        if not hasattr(self, "_spectro_detail_refresh_timer"):
            return
        self._spectro_detail_refresh_timer.start()

    def _mark_selection_in(self) -> None:
        if self.dataset is None:
            return
        anchor = self._playhead_ts or self._hover_ts or self.dataset.start_ts
        if not self._selection_visible:
            self._set_selection_region(anchor, min(anchor + 30.0, self.dataset.end_ts))
            return
        start_ts, end_ts = self._get_selection_region()
        if anchor > end_ts:
            end_ts = anchor
        self._set_selection_region(anchor, end_ts)

    def _mark_selection_out(self) -> None:
        if self.dataset is None:
            return
        anchor = self._playhead_ts or self._hover_ts or self.dataset.start_ts
        if not self._selection_visible:
            start_guess = max(self.dataset.start_ts, anchor - 30.0)
            self._set_selection_region(start_guess, anchor)
            return
        start_ts, end_ts = self._get_selection_region()
        if anchor < start_ts:
            start_ts = anchor
        self._set_selection_region(start_ts, anchor)

    def _clear_selection(self) -> None:
        self._selection_visible = False
        self.selection_region_wave.hide()
        self.selection_region_top.hide()
        self.selection_region_bottom.hide()
        self.selection_value_label.setText("Selection: --")
        self.selection_len_label.setText("Length: --")
        if hasattr(self, "selection_summary_text"):
            self.selection_summary_text.setPlainText("")

    def _on_loop_toggled(self, checked: bool) -> None:
        if checked and not self._selection_visible and self.dataset is not None:
            anchor = self._playhead_ts or self._hover_ts or self.dataset.start_ts
            self._set_selection_region(anchor, min(anchor + 30.0, self.dataset.end_ts))
        self._update_selection_labels()

    def _on_theme_toggle(self, checked: bool) -> None:
        self._apply_theme("dark" if checked else "light")

    def _open_interface_tab(self) -> None:
        if hasattr(self, "side_tabs"):
            for i in range(self.side_tabs.count()):
                if self.side_tabs.tabText(i) == "Interface":
                    self.side_tabs.setCurrentIndex(i)
                    break
        self._set_quick_status("Interface settings")

    @Slot(float, float, bool)
    def _on_shift_drag_selection(self, start_ts: float, end_ts: float, finished: bool) -> None:
        if self.dataset is None:
            return
        self._set_selection_region(start_ts, end_ts, update_summary=bool(finished))

    @Slot(float)
    def _on_plot_click_place_playhead(self, ts: float) -> None:
        if self.dataset is None:
            return
        self._set_playhead_ts(ts)
        self.player.seek_to_ts(ts, auto_play=False)

    def _get_selection_region(self) -> tuple[float, float]:
        region = self.selection_region_top.getRegion()
        start_ts, end_ts = float(region[0]), float(region[1])
        if start_ts > end_ts:
            start_ts, end_ts = end_ts, start_ts
        return start_ts, end_ts

    def _set_selection_region(self, start_ts: float, end_ts: float, update_summary: bool = True) -> None:
        if self.dataset is not None:
            start_ts = max(self.dataset.start_ts, start_ts)
            end_ts = min(self.dataset.end_ts, end_ts)
        if end_ts < start_ts:
            start_ts, end_ts = end_ts, start_ts
        if abs(end_ts - start_ts) < 0.05:
            end_ts = start_ts + 0.05
        self._selection_visible = True
        self._syncing_selection_region = True
        try:
            self.selection_region_wave.setRegion((start_ts, end_ts))
            self.selection_region_top.setRegion((start_ts, end_ts))
            self.selection_region_bottom.setRegion((start_ts, end_ts))
        finally:
            self._syncing_selection_region = False
        self.selection_region_wave.show()
        self.selection_region_top.show()
        self.selection_region_bottom.show()
        self._update_selection_labels(update_summary=update_summary)

    def _on_selection_region_changed(self, source: str) -> None:
        if self._syncing_selection_region:
            return
        region_map = {
            "wave": self.selection_region_wave,
            "top": self.selection_region_top,
            "bottom": self.selection_region_bottom,
        }
        src = region_map.get(source)
        if src is None:
            return
        region = src.getRegion()
        self._syncing_selection_region = True
        try:
            for key, dst in region_map.items():
                if key == source:
                    continue
                dst.setRegion(region)
        finally:
            self._syncing_selection_region = False
        self._selection_visible = True
        self.selection_region_wave.show()
        self.selection_region_top.show()
        self.selection_region_bottom.show()
        self._update_selection_labels(update_summary=False)

    def _on_selection_region_finished(self, *args) -> None:
        self._update_selection_labels(update_summary=True)

    def _update_selection_labels(self, update_summary: bool = True) -> None:
        if not self._selection_visible:
            self.selection_value_label.setText("Selection: --")
            self.selection_len_label.setText("Length: --")
            if update_summary:
                self._update_selection_summary()
            return
        start_ts, end_ts = self._get_selection_region()
        self.selection_value_label.setText(
            f"Selection: {self._format_abs_ts(start_ts)} -> {self._format_abs_ts(end_ts)}"
        )
        length_s = max(0.0, end_ts - start_ts)
        loop_tag = " (loop on)" if self.loop_button.isChecked() else ""
        self.selection_len_label.setText(f"Length: {self._format_duration(length_s)}{loop_tag}")
        if update_summary:
            self._update_selection_summary()

    def _format_abs_ts(self, ts: float | None) -> str:
        if ts is None:
            return "--"
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

    def _format_duration(self, seconds: float) -> str:
        total_ms = int(round(max(0.0, seconds) * 1000.0))
        hrs, rem = divmod(total_ms, 3600_000)
        mins, rem = divmod(rem, 60_000)
        secs, ms = divmod(rem, 1000)
        if hrs:
            return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"
        return f"{mins:02d}:{secs:02d}.{ms:03d}"

    def _window_record_overlaps(self, start_ts: float, end_ts: float) -> list[tuple[object, float]]:
        dataset = self.dataset
        if dataset is None or not dataset.records:
            return []
        if end_ts < start_ts:
            start_ts, end_ts = end_ts, start_ts
        overlaps: list[tuple[object, float]] = []
        for rec in dataset.records:
            overlap_s = min(end_ts, rec.end_ts) - max(start_ts, rec.start_ts)
            if overlap_s > 0:
                overlaps.append((rec, float(overlap_s)))
        return overlaps

    def _weighted_mean_std(self, values: list[float], weights: list[float]) -> tuple[float | None, float | None]:
        if not values or not weights or len(values) != len(weights):
            return None, None
        v = np.asarray(values, dtype=float)
        w = np.asarray(weights, dtype=float)
        mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
        if not np.any(mask):
            return None, None
        v = v[mask]
        w = w[mask]
        wsum = float(np.sum(w))
        if wsum <= 0:
            return None, None
        mean = float(np.sum(v * w) / wsum)
        var = float(np.sum(w * (v - mean) ** 2) / wsum)
        return mean, float(np.sqrt(max(0.0, var)))

    def _mean_sd(self, values: list[float]) -> tuple[float | None, float | None]:
        clean = [float(v) for v in values if v is not None and np.isfinite(float(v))]
        if not clean:
            return None, None
        if len(clean) == 1:
            return clean[0], 0.0
        arr = np.asarray(clean, dtype=float)
        return float(np.mean(arr)), float(np.std(arr, ddof=1))

    def _fmt_db_stats(self, mean: float | None, sd: float | None) -> str:
        if mean is None:
            return "-"
        if sd is None:
            return f"{mean:.1f} dB"
        return f"{mean:.1f} dB (+/- {sd:.1f})"

    def _format_window_summary_text(self, summary: dict, heading: str = "Selection") -> str:
        if not summary.get("has_overlap"):
            return f"{heading}\nNo overlapping 5-minute records in selected range."
        threshold_db = float(summary.get("lafmax_threshold_db", self._night_event_threshold_db()))
        nth_rank = int(summary.get("lafmax_nth_rank", self._night_nth_rank()))
        lines = [
            heading,
            f"Start: {self._format_abs_ts(summary['start_ts'])}",
            f"Stop:  {self._format_abs_ts(summary['end_ts'])}",
            f"Span:  {self._format_duration(summary['window_s'])}",
            f"Coverage from records: {self._format_duration(summary['coverage_s'])} ({summary['coverage_pct']:.1f}%)",
            f"Intervals touched: {summary['interval_count']}",
            "",
            "Metrics within window:",
            f"LAeq,T (energy-avg): {self._fmt_db(summary['laeq_energy_db'])} dB",
            f"LAeq (weighted mean): {self._fmt_db(summary['laeq_weighted_mean_db'])} dB",
            f"LAeq (weighted sd): {self._fmt_db(summary['laeq_weighted_sd_db'])} dB",
            f"LA10 (weighted mean): {self._fmt_db(summary.get('la10_weighted_mean_db'))} dB",
            f"LA10 (weighted sd): {self._fmt_db(summary.get('la10_weighted_sd_db'))} dB",
            f"LA90 (weighted mean): {self._fmt_db(summary['la90_weighted_mean_db'])} dB",
            f"LA90 (weighted sd): {self._fmt_db(summary['la90_weighted_sd_db'])} dB",
            f"LAFmax (max): {self._fmt_db(summary['lafmax_max_db'])} dB(A)",
            f"LAFmax > {threshold_db:.1f} dB(A) count: {summary['lafmax_gt80_count']}",
        ]
        if summary.get("lafmax_11th_highest_db") is not None:
            lines.append(f"{nth_rank}th highest LAFmax: {self._fmt_db(summary['lafmax_11th_highest_db'])} dB(A)")
        return "\n".join(lines)

    def _compute_window_summary(self, start_ts: float, end_ts: float) -> dict:
        if end_ts < start_ts:
            start_ts, end_ts = end_ts, start_ts
        window_s = max(0.0, float(end_ts - start_ts))
        overlaps = self._window_record_overlaps(start_ts, end_ts)
        coverage_s = float(sum(ov for _, ov in overlaps))

        laeq_vals: list[float] = []
        laeq_wts: list[float] = []
        laeq_energy_sum = 0.0
        laeq_energy_wt = 0.0
        la10_vals: list[float] = []
        la10_wts: list[float] = []
        la90_vals: list[float] = []
        la90_wts: list[float] = []
        lafmax_vals: list[float] = []
        threshold_db = self._night_event_threshold_db()
        nth_rank = self._night_nth_rank()

        for rec, ov in overlaps:
            if rec.laeq is not None and np.isfinite(float(rec.laeq)):
                laeq_vals.append(float(rec.laeq))
                laeq_wts.append(ov)
                laeq_energy_sum += ov * (10.0 ** (float(rec.laeq) / 10.0))
                laeq_energy_wt += ov
            la10_val = self._record_la10(rec)
            if la10_val is not None and np.isfinite(float(la10_val)):
                la10_vals.append(float(la10_val))
                la10_wts.append(ov)
            if rec.la90 is not None and np.isfinite(float(rec.la90)):
                la90_vals.append(float(rec.la90))
                la90_wts.append(ov)
            if rec.lafmax is not None and np.isfinite(float(rec.lafmax)):
                lafmax_vals.append(float(rec.lafmax))

        laeq_energy_db = (10.0 * np.log10(laeq_energy_sum / laeq_energy_wt)) if laeq_energy_wt > 0 else None
        laeq_w_mean, laeq_w_sd = self._weighted_mean_std(laeq_vals, laeq_wts)
        la10_w_mean, la10_w_sd = self._weighted_mean_std(la10_vals, la10_wts)
        la90_w_mean, la90_w_sd = self._weighted_mean_std(la90_vals, la90_wts)

        lafmax_sorted = sorted(lafmax_vals, reverse=True)
        return {
            "start_ts": start_ts,
            "end_ts": end_ts,
            "window_s": window_s,
            "coverage_s": coverage_s,
            "coverage_pct": (100.0 * coverage_s / window_s) if window_s > 0 else 0.0,
            "interval_count": len(overlaps),
            "has_overlap": bool(overlaps),
            "laeq_energy_db": float(laeq_energy_db) if laeq_energy_db is not None and np.isfinite(laeq_energy_db) else None,
            "laeq_weighted_mean_db": laeq_w_mean,
            "laeq_weighted_sd_db": laeq_w_sd,
            "la10_weighted_mean_db": la10_w_mean,
            "la10_weighted_sd_db": la10_w_sd,
            "la90_weighted_mean_db": la90_w_mean,
            "la90_weighted_sd_db": la90_w_sd,
            "lafmax_max_db": (max(lafmax_vals) if lafmax_vals else None),
            "lafmax_gt80_count": sum(1 for v in lafmax_vals if v > threshold_db),
            "lafmax_11th_highest_db": (lafmax_sorted[nth_rank - 1] if len(lafmax_sorted) >= nth_rank else None),
            "lafmax_threshold_db": threshold_db,
            "lafmax_nth_rank": nth_rank,
            "lafmax_values": lafmax_vals,
            "laeq_energy_sum": laeq_energy_sum,
            "laeq_energy_wt": laeq_energy_wt,
        }

    def _update_selection_summary(self) -> None:
        if not hasattr(self, "selection_summary_text"):
            return
        if not self._selection_visible:
            self.selection_summary_text.setPlainText("")
            return
        start_ts, end_ts = self._get_selection_region()
        summary = self._compute_window_summary(start_ts, end_ts)
        self.selection_summary_text.setPlainText(self._format_window_summary_text(summary, heading="Selection Window"))

    def _run_day_night_presets(self) -> None:
        dataset = self.dataset
        if dataset is None or not dataset.records:
            if hasattr(self, "preset_summary_text"):
                self.preset_summary_text.setPlainText("")
            return

        start_dt = datetime.fromtimestamp(dataset.start_ts)
        end_dt = datetime.fromtimestamp(dataset.end_ts)
        day_cursor = (start_dt - timedelta(days=1)).date()
        end_day = end_dt.date()

        periods: list[dict] = []
        while day_cursor <= end_day:
            base = datetime(day_cursor.year, day_cursor.month, day_cursor.day)
            day_start = base + timedelta(hours=7)
            day_end = base + timedelta(hours=23)
            night_start = base + timedelta(hours=23)
            night_end = base + timedelta(days=1, hours=7)
            periods.append({"kind": "day", "label": f"{day_cursor:%Y-%m-%d} Day", "start_ts": day_start.timestamp(), "end_ts": day_end.timestamp()})
            periods.append(
                {
                    "kind": "night",
                    "label": f"{day_cursor:%Y-%m-%d} Night",
                    "start_ts": night_start.timestamp(),
                    "end_ts": night_end.timestamp(),
                }
            )
            day_cursor += timedelta(days=1)

        for period in periods:
            overlap_start = max(dataset.start_ts, period["start_ts"])
            overlap_end = min(dataset.end_ts, period["end_ts"])
            period["overlap_s"] = max(0.0, overlap_end - overlap_start)
            period["summary"] = self._compute_window_summary(period["start_ts"], period["end_ts"]) if period["overlap_s"] > 0 else None

        day_periods = [p for p in periods if p["kind"] == "day" and p["summary"] and p["summary"]["has_overlap"]]
        night_periods = [p for p in periods if p["kind"] == "night" and p["summary"] and p["summary"]["has_overlap"]]

        text = self._format_day_night_preset_text(day_periods, night_periods)
        self.preset_summary_text.setPlainText(text)

    def _aggregate_period_group(self, periods: list[dict]) -> dict:
        laeq_energy_sum = 0.0
        laeq_energy_wt = 0.0
        laeq_period_vals: list[float] = []
        la10_period_vals: list[float] = []
        la90_period_vals: list[float] = []
        lafmax_period_vals: list[float] = []
        coverages_h: list[float] = []
        for p in periods:
            s = p["summary"]
            if not s:
                continue
            coverages_h.append(float(s["coverage_s"]) / 3600.0)
            if s.get("laeq_energy_wt", 0) > 0:
                laeq_energy_sum += float(s["laeq_energy_sum"])
                laeq_energy_wt += float(s["laeq_energy_wt"])
            if s.get("laeq_energy_db") is not None:
                laeq_period_vals.append(float(s["laeq_energy_db"]))
            if s.get("la10_weighted_mean_db") is not None:
                la10_period_vals.append(float(s["la10_weighted_mean_db"]))
            if s.get("la90_weighted_mean_db") is not None:
                la90_period_vals.append(float(s["la90_weighted_mean_db"]))
            if s.get("lafmax_max_db") is not None:
                lafmax_period_vals.append(float(s["lafmax_max_db"]))

        pooled_laeq = (10.0 * np.log10(laeq_energy_sum / laeq_energy_wt)) if laeq_energy_wt > 0 else None
        laeq_mean, laeq_sd = self._mean_sd(laeq_period_vals)
        la10_mean, la10_sd = self._mean_sd(la10_period_vals)
        la90_mean, la90_sd = self._mean_sd(la90_period_vals)
        lafmax_mean, lafmax_sd = self._mean_sd(lafmax_period_vals)
        coverage_mean, coverage_sd = self._mean_sd(coverages_h)
        return {
            "period_count": len(periods),
            "pooled_laeq_db": float(pooled_laeq) if pooled_laeq is not None and np.isfinite(pooled_laeq) else None,
            "laeq_period_mean_db": laeq_mean,
            "laeq_period_sd_db": laeq_sd,
            "la10_period_mean_db": la10_mean,
            "la10_period_sd_db": la10_sd,
            "la90_period_mean_db": la90_mean,
            "la90_period_sd_db": la90_sd,
            "lafmax_period_mean_db": lafmax_mean,
            "lafmax_period_sd_db": lafmax_sd,
            "coverage_mean_h": coverage_mean,
            "coverage_sd_h": coverage_sd,
            "coverage_total_h": sum(coverages_h),
        }

    def _format_day_night_preset_text(self, day_periods: list[dict], night_periods: list[dict]) -> str:
        threshold_db = self._night_event_threshold_db()
        nth_rank = self._night_nth_rank()
        lines: list[str] = []
        lines.append("Preset Summary: Day (07:00-23:00) and Night (23:00-07:00)")
        lines.append("Variation across multiple periods is reported as mean +/- SD.")
        lines.append("")

        for title, periods in (("DAYTIME 07:00-23:00", day_periods), ("NIGHTTIME 23:00-07:00", night_periods)):
            lines.append(title)
            if not periods:
                lines.append("No overlapping periods in dataset.")
                lines.append("")
                continue
            agg = self._aggregate_period_group(periods)
            lines.append(f"Periods with data: {agg['period_count']}")
            lines.append(f"Coverage total: {agg['coverage_total_h']:.2f} h")
            if agg["coverage_mean_h"] is not None:
                lines.append(
                    f"Coverage per period: {agg['coverage_mean_h']:.2f} h (+/- {float(agg['coverage_sd_h'] or 0.0):.2f})"
                )
            lines.append(f"Pooled LAeq,T: {self._fmt_db(agg['pooled_laeq_db'])} dB")
            lines.append(f"Per-period LAeq,T: {self._fmt_db_stats(agg['laeq_period_mean_db'], agg['laeq_period_sd_db'])}")
            lines.append(f"Per-period LA10: {self._fmt_db_stats(agg.get('la10_period_mean_db'), agg.get('la10_period_sd_db'))}")
            lines.append(f"Per-period LA90: {self._fmt_db_stats(agg['la90_period_mean_db'], agg['la90_period_sd_db'])}")
            lines.append(
                f"Per-period max LAFmax: {self._fmt_db_stats(agg['lafmax_period_mean_db'], agg['lafmax_period_sd_db'])}"
            )

            if title.startswith("NIGHTTIME"):
                counts = [int(p["summary"]["lafmax_gt80_count"]) for p in periods if p.get("summary")]
                count_mean, count_sd = self._mean_sd([float(c) for c in counts])
                elevens = [
                    float(p["summary"]["lafmax_11th_highest_db"])
                    for p in periods
                    if p.get("summary") and p["summary"].get("lafmax_11th_highest_db") is not None
                ]
                elev_mean, elev_sd = self._mean_sd(elevens)
                lines.append(
                    f"LAFmax > {threshold_db:.1f} dB(A) events per night: "
                    f"{(f'{count_mean:.1f} (+/- {float(count_sd or 0.0):.1f})' if count_mean is not None else '-')} "
                    f"(total {sum(counts)})"
                )
                if elev_mean is not None:
                    lines.append(
                        f"{nth_rank}th highest LAFmax per night: {elev_mean:.1f} dB(A) (+/- {float(elev_sd or 0.0):.1f}) "
                        f"(nights with >={nth_rank} events: {len(elevens)})"
                    )
                else:
                    lines.append(f"{nth_rank}th highest LAFmax per night: insufficient events in available night periods")

            lines.append("Period detail:")
            for p in periods:
                s = p["summary"]
                coverage_h = float(s["coverage_s"]) / 3600.0
                coverage_pct = float(s["coverage_pct"])
                detail = (
                    f"  {p['label']}: cov {coverage_h:.2f} h ({coverage_pct:.0f}%), "
                    f"LAeq,T {self._fmt_db(s['laeq_energy_db'])}, "
                    f"LA10 {self._fmt_db(s.get('la10_weighted_mean_db'))}, "
                    f"LA90 {self._fmt_db(s['la90_weighted_mean_db'])}, "
                    f"LAFmax {self._fmt_db(s['lafmax_max_db'])}"
                )
                if p["kind"] == "night":
                    detail += f", >{threshold_db:.1f} count {int(s['lafmax_gt80_count'])}"
                    if s.get("lafmax_11th_highest_db") is not None:
                        detail += f", {nth_rank}th {self._fmt_db(s['lafmax_11th_highest_db'])}"
                lines.append(detail)
            lines.append("")

        return "\n".join(lines).rstrip()

    def _on_player_state_text(self, text: str) -> None:
        self.transport_status_label.setText(text)
        self._set_quick_status(text)

    def _on_playback_active_changed(self, active: bool) -> None:
        self.play_button.setEnabled(not active)
        self.pause_button.setEnabled(active)
        if not active:
            self._set_audio_level_target(0.0)

    def _on_player_error(self, error_text: str) -> None:
        self.transport_status_label.setText(error_text)
        self._set_quick_status(error_text)
        self.notes_text.appendPlainText(f"Audio error: {error_text}")
        self._set_audio_level_target(0.0)

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.open_button.setEnabled(enabled)
        self.reload_button.setEnabled(enabled)
        self.play_button.setEnabled(enabled)
        self.pause_button.setEnabled(enabled and self.player.is_playing())
        self.stop_button.setEnabled(enabled)
        self.mute_button.setEnabled(enabled)
        self.volume_slider.setEnabled(enabled)
        self.level_meter.setEnabled(enabled)
        self.play_selection_button.setEnabled(enabled)
        self.mark_in_button.setEnabled(enabled)
        self.mark_out_button.setEnabled(enabled)
        self.clear_selection_button.setEnabled(enabled)
        self.zoom_selection_button.setEnabled(enabled)
        self.fit_view_button.setEnabled(enabled)
        self.loop_button.setEnabled(enabled)
        self.run_presets_button.setEnabled(enabled)
        self.theme_toggle_button.setEnabled(True)
        if hasattr(self, "spectrogram_palette_combo"):
            self.spectrogram_palette_combo.setEnabled(True)
        if hasattr(self, "spectrogram_scale_combo"):
            self.spectrogram_scale_combo.setEnabled(True)
        for name in (
            "prev_anomaly_button",
            "next_anomaly_button",
            "prev_audio_button",
            "next_audio_button",
            "snap_selection_button",
            "apply_trim_button",
            "clear_trim_button",
            "sel_30s_button",
            "sel_1m_button",
            "sel_5m_button",
            "copy_cursor_button",
            "copy_selection_button",
            "copy_preset_button",
            "export_anomalies_button",
            "toggle_laeq_button",
            "toggle_la10_button",
            "toggle_la90_button",
            "toggle_lafmax_button",
            "toggle_grid_button",
            "follow_playhead_button",
            "follow_mode_combo",
            "night_threshold_spin",
            "night_nth_spin",
            "interface_preset_combo",
            "interface_tone_slider",
            "interface_hue_slider",
            "interface_sat_slider",
            "interface_tint_slider",
            "interface_opacity_slider",
            "interface_reset_button",
        ):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(enabled)

    def load_kit_folder(self, folder: str | Path) -> None:
        path = Path(folder)
        if self._load_thread is not None and self._load_thread.isRunning():
            return
        self._dataset_generation += 1
        self._cancel_detail_job(wait_ms=50)
        self._spectrogram_detail_cache.clear()
        self._detail_pending_recompute = False
        self._survey_trim_bounds = None
        self._set_controls_enabled(False)
        self.path_label.setText(str(path))
        self.summary_label.setText("Loading kit...")
        self.snapshot_label.setText(
            "Parsing NorXfer exports, stitching timeline, building waveform + spectrogram overview "
            "(detail spectrogram loads on zoom)..."
        )
        self.transport_status_label.setText("Loading")
        self.load_progress.show()
        self.load_progress.setValue(0)
        self.notes_text.clear()
        self.selection_summary_text.clear()
        self.preset_summary_text.clear()
        self._update_trim_status_label()

        self._load_thread = QThread(self)
        self._load_worker = KitLoaderWorker(path)
        self._load_worker.moveToThread(self._load_thread)

        self._load_thread.started.connect(self._load_worker.run)
        self._load_worker.progress.connect(self._on_loader_progress)
        self._load_worker.finished.connect(self._on_loader_finished)
        self._load_worker.failed.connect(self._on_loader_failed)

        self._load_worker.finished.connect(self._load_thread.quit)
        self._load_worker.failed.connect(self._load_thread.quit)
        self._load_thread.finished.connect(self._cleanup_loader_thread)

        self._load_thread.start()

    @Slot(str, int, int)
    def _on_loader_progress(self, stage: str, done: int, total: int) -> None:
        total = max(total, 1)
        pct = int(round(100 * (done / total)))
        self.load_progress.setValue(max(0, min(100, pct)))
        self.summary_label.setText(f"{stage} ({done}/{total})")
        self._set_quick_status(f"{stage} {pct}%")

    @Slot(object)
    def _on_loader_finished(self, dataset: KitDataset) -> None:
        self._dataset_generation += 1
        self._cancel_detail_job(wait_ms=50)
        self._spectrogram_detail_cache.clear()
        self._full_dataset = dataset
        self._survey_trim_bounds = None
        self.dataset = dataset
        self.player.set_dataset(dataset)
        self._render_dataset(dataset)
        self._update_trim_status_label()
        self.load_progress.hide()
        self._set_controls_enabled(True)
        self.pause_button.setEnabled(False)
        self.transport_status_label.setText("Ready")
        self._set_quick_status("Ready")

    @Slot(str)
    def _on_loader_failed(self, error_trace: str) -> None:
        self.load_progress.hide()
        self._set_controls_enabled(True)
        self.summary_label.setText("Failed to load kit")
        self.snapshot_label.setText("Load failed. Check notes/error trace.")
        self.transport_status_label.setText("Load failed")
        self._set_quick_status("Load failed")
        self.notes_text.setPlainText(error_trace)
        QMessageBox.critical(self, "Load Failed", error_trace)

    @Slot()
    def _cleanup_loader_thread(self) -> None:
        if self._load_worker is not None:
            self._load_worker.deleteLater()
        if self._load_thread is not None:
            self._load_thread.deleteLater()
        self._load_worker = None
        self._load_thread = None

    def _cancel_detail_job(self, wait_ms: int = 0) -> None:
        self._detail_pending_recompute = False
        if self._detail_thread is None:
            self._detail_job_active = False
            return
        try:
            self._detail_thread.quit()
            if wait_ms > 0:
                self._detail_thread.wait(wait_ms)
        except Exception:
            pass

    def _start_detail_compute_job(
        self,
        idxs: list[int],
        cols_per_5min: int,
        fft_size: int,
        expected_rate: int | None,
    ) -> None:
        dataset = self.dataset
        if dataset is None:
            return
        if self._detail_job_active:
            self._detail_pending_recompute = True
            self._set_detail_compute_status("Queued")
            return
        if self._detail_thread is not None:
            self._detail_pending_recompute = True
            self._set_detail_compute_status("Queued")
            return
        if not idxs:
            return

        self._detail_request_seq += 1
        request_id = self._detail_request_seq
        worker = SpectrogramDetailWorker(
            dataset=dataset,
            dataset_generation=self._dataset_generation,
            request_id=request_id,
            idxs=idxs,
            cols_per_5min=cols_per_5min,
            fft_size=fft_size,
            expected_rate=expected_rate,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_detail_job_finished)
        worker.failed.connect(self._on_detail_job_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._cleanup_detail_thread)

        self._detail_thread = thread
        self._detail_worker = worker
        self._detail_job_active = True
        self._set_detail_compute_status("Computing…")
        thread.start()

    @Slot(object)
    def _on_detail_job_finished(self, payload: object) -> None:
        self._detail_job_active = False
        try:
            data = payload if isinstance(payload, dict) else {}
            if int(data.get("dataset_generation", -1)) != self._dataset_generation:
                return
            rows = data.get("rows", [])
            cols_per_5min = int(data.get("cols_per_5min", 0))
            fft_size = int(data.get("fft_size", 0))
            for row in rows:
                if not isinstance(row, (tuple, list)) or len(row) != 3:
                    continue
                idx, tile, tile_freq = row
                key = (int(idx), cols_per_5min, fft_size)
                self._spectrogram_detail_cache[key] = (tile, tile_freq)
            self._trim_spectrogram_detail_cache()
        finally:
            self._set_detail_compute_status("Refining")
            self._schedule_spectrogram_refresh()

    @Slot(str)
    def _on_detail_job_failed(self, error_trace: str) -> None:
        self._detail_job_active = False
        # Keep UI running; surface only a compact status line and append trace to notes for debugging.
        self.transport_status_label.setText("Spectrogram detail error")
        self._set_detail_compute_status("Error")
        try:
            self.notes_text.appendPlainText("Spectrogram detail error:\n" + error_trace.strip())
        except Exception:
            pass

    @Slot()
    def _cleanup_detail_thread(self) -> None:
        if self._detail_worker is not None:
            self._detail_worker.deleteLater()
        if self._detail_thread is not None:
            self._detail_thread.deleteLater()
        self._detail_worker = None
        self._detail_thread = None
        self._detail_job_active = False
        if self._detail_pending_recompute:
            self._detail_pending_recompute = False
            self._schedule_spectrogram_refresh()
        else:
            self._set_detail_compute_status("Idle")

    def _render_dataset(self, dataset: KitDataset) -> None:
        self.notes_text.clear()
        if dataset.notes:
            self.notes_text.setPlainText("\n".join(dict.fromkeys(dataset.notes)))

        day_names = sorted({rec.day_folder.name for rec in dataset.records})
        start_dt = datetime.fromtimestamp(dataset.start_ts)
        end_dt = datetime.fromtimestamp(dataset.end_ts)
        self.summary_label.setText(
            f"{len(dataset.records)} intervals across {len(day_names)} day folders "
            f"({start_dt:%Y-%m-%d %H:%M} to {end_dt:%Y-%m-%d %H:%M}) | "
            f"Audio linked: {dataset.audio_record_count}/{len(dataset.records)} | "
            f"LA90 source: {dataset.la90_label}"
        )
        monitored_h = (dataset.duration_s / 3600.0) if dataset.duration_s else 0.0
        audio_pct = (100.0 * dataset.audio_record_count / len(dataset.records)) if dataset.records else 0.0
        self.snapshot_label.setText(
            f"Workflow: inspect anomalies -> audition audio -> quantify windows/day-night. "
            f"Duration {monitored_h:.1f} h | Audio coverage {audio_pct:.0f}% | "
            f"Lazy audio playback + adaptive spectrogram detail | "
            f"Shortcuts: Space play/pause, Shift+drag select, F fit, Shift+Z zoom sel."
        )
        if self._survey_trim_bounds is not None and self._full_dataset is not None:
            full_count = len(self._full_dataset.records)
            self.snapshot_label.setText(
                self.snapshot_label.text() + f" | Survey trim active ({len(dataset.records)}/{full_count} intervals shown)"
            )
        self.path_label.setText(str(dataset.kit_path))

        self._render_waveform_preview(dataset)
        self._render_metrics_plot(dataset)
        self._render_spectrogram(dataset)
        self._populate_anomaly_table(dataset)

        self.metrics_plot.enableAutoRange(axis="y", enable=True)
        self.spectro_plot.enableAutoRange(axis="y", enable=False)
        self.waveform_plot.setXRange(dataset.start_ts, dataset.end_ts, padding=0.01)
        self._apply_navigation_limits(dataset)
        self._refresh_plot_appearance()
        self._update_visible_span_label()
        self._set_quick_status("Dataset loaded")
        self._update_trim_status_label()

        # Re-apply current visibility toggles after render.
        self._set_series_visible("laeq", self.toggle_laeq_button.isChecked())
        self._set_series_visible("la10", self.toggle_la10_button.isChecked())
        self._set_series_visible("la90", self.toggle_la90_button.isChecked())
        self._set_series_visible("lafmax", self.toggle_lafmax_button.isChecked())

        self._clear_selection()
        self._set_playhead_ts(dataset.start_ts)
        self._update_cursor_readout(dataset.start_ts)
        self.timecode_cursor_value.setText(self._format_abs_ts(dataset.start_ts))
        self._run_day_night_presets()
        if hasattr(self, "side_tabs"):
            self.side_tabs.setCurrentIndex(0)

    def _render_waveform_preview(self, dataset: KitDataset) -> None:
        if not getattr(dataset, "waveform_tiles", None):
            self.waveform_pos_curve.setData([], [])
            self.waveform_neg_curve.setData([], [])
            self.waveform_plot.setTitle("Waveform")
            return

        xs: list[float] = []
        y_pos: list[float] = []
        y_neg: list[float] = []
        prev_end: float | None = None

        for tile in dataset.waveform_tiles:
            n = int(tile.y_max.size)
            if n <= 0:
                continue
            if prev_end is not None and (tile.x_start_ts - prev_end) > 2.0:
                xs.append(tile.x_start_ts)
                y_pos.append(float("nan"))
                y_neg.append(float("nan"))
            x = np.linspace(tile.x_start_ts, tile.x_end_ts, n, endpoint=False, dtype=float)
            xs.extend(x.tolist())
            y_pos.extend(np.asarray(tile.y_max, dtype=float).tolist())
            y_neg.extend(np.asarray(tile.y_min, dtype=float).tolist())
            prev_end = tile.x_end_ts

        self.waveform_pos_curve.setData(np.asarray(xs, dtype=float), np.asarray(y_pos, dtype=float), connect="finite")
        self.waveform_neg_curve.setData(np.asarray(xs, dtype=float), np.asarray(y_neg, dtype=float), connect="finite")
        self.waveform_plot.setTitle("Waveform")
        self.waveform_plot.setYRange(-1.05, 1.05, padding=0.0)

    def _apply_navigation_limits(self, dataset: KitDataset) -> None:
        total_span = max(1.0, float(dataset.end_ts - dataset.start_ts))
        max_x_range = total_span * 1.001
        min_x_range = min(max(0.25, total_span / 5000.0), total_span)

        # Lock waveform vertical range and prevent zooming out wider than full timeline.
        wave_vb = self.waveform_plot.getPlotItem().vb
        wave_vb.setMouseEnabled(x=True, y=False)
        wave_vb.setLimits(
            xMin=dataset.start_ts,
            xMax=dataset.end_ts,
            minXRange=min_x_range,
            maxXRange=max_x_range,
            yMin=-1.05,
            yMax=1.05,
            minYRange=2.10,
            maxYRange=2.10,
        )

        # Spectrogram vertical display is fixed for this overview panel (RX-style horizontal navigation).
        spec_vb = self.spectro_plot.getPlotItem().vb
        spec_vb.setMouseEnabled(x=True, y=False)
        spec_ymin, spec_ymax = self.spectro_plot.viewRange()[1]
        spec_span = max(1e-6, spec_ymax - spec_ymin)
        spec_vb.setLimits(
            xMin=dataset.start_ts,
            xMax=dataset.end_ts,
            minXRange=min_x_range,
            maxXRange=max_x_range,
            yMin=spec_ymin,
            yMax=spec_ymax,
            minYRange=spec_span,
            maxYRange=spec_span,
        )

        # Metrics panel also navigates in X only; Y is auto-fit then locked.
        metrics_vb = self.metrics_plot.getPlotItem().vb
        metrics_vb.setMouseEnabled(x=True, y=False)
        metric_values: list[float] = []
        for rec in dataset.records:
            for v in (rec.laeq, rec.lafmax, self._record_la10(rec), rec.la90):
                if v is None:
                    continue
                try:
                    fv = float(v)
                except Exception:
                    continue
                if np.isfinite(fv):
                    metric_values.append(fv)
        if metric_values:
            met_ymin = min(metric_values)
            met_ymax = max(metric_values)
            pad = max(1.5, (met_ymax - met_ymin) * 0.08)
            met_ymin -= pad
            met_ymax += pad
        else:
            met_ymin, met_ymax = self.metrics_plot.viewRange()[1]
        met_span = max(1e-6, met_ymax - met_ymin)
        self.metrics_plot.setYRange(met_ymin, met_ymax, padding=0.0)
        metrics_vb.setLimits(
            xMin=dataset.start_ts,
            xMax=dataset.end_ts,
            minXRange=min_x_range,
            maxXRange=max_x_range,
            yMin=met_ymin,
            yMax=met_ymax,
            minYRange=met_span,
            maxYRange=met_span,
        )

    def _render_metrics_plot(self, dataset: KitDataset) -> None:
        x_laeq, y_laeq = self._series_with_gap_breaks(dataset, "laeq")
        x_la10, y_la10 = self._series_with_gap_breaks(dataset, "la10")
        x_la90, y_la90 = self._series_with_gap_breaks(dataset, "la90")
        x_max_line, y_max_line = self._interval_constant_segments(dataset, "lafmax")
        x_max_pts = np.asarray([rec.start_ts + max(0.0, rec.duration_s * 0.5) for rec in dataset.records], dtype=float)
        y_max_pts = np.asarray([np.nan if rec.lafmax is None else rec.lafmax for rec in dataset.records], dtype=float)

        self.laeq_curve.setData(x_laeq, y_laeq, connect="finite")
        self.la10_curve.setData(x_la10, y_la10, connect="finite")
        self.la90_curve.setData(x_la90, y_la90, connect="finite")
        self.lafmax_curve.setData(x_max_line, y_max_line, connect="finite")
        if hasattr(self, "lafmax_points"):
            self.lafmax_points.setData(x_max_pts, y_max_pts, connect="finite")

    def _series_with_gap_breaks(self, dataset: KitDataset, attr: str) -> tuple[np.ndarray, np.ndarray]:
        xs: list[float] = []
        ys: list[float] = []
        prev_end: float | None = None
        for rec in dataset.records:
            if attr == "la10":
                value = self._record_la10(rec)
            else:
                value = getattr(rec, attr, None)
            if prev_end is not None:
                expected_gap = max(5.0, rec.duration_s * 1.15)
                if (rec.start_ts - prev_end) > expected_gap:
                    xs.append(rec.start_ts)
                    ys.append(float("nan"))
            xs.append(rec.start_ts)
            ys.append(float("nan") if value is None else float(value))
            prev_end = rec.end_ts
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)

    def _record_la10(self, rec) -> float | None:
        perc = getattr(rec, "percentile_values", None) or {}
        exact_vals: list[float] = []
        proxy_vals: list[float] = []
        for key, value in perc.items():
            try:
                fv = float(value)
            except Exception:
                continue
            if not np.isfinite(fv):
                continue
            k = str(key).lower().replace(" ", "")
            proxy_vals.append(fv)
            if k in {"la10", "laf10", "laeq10"} or "perc10" in k:
                exact_vals.append(fv)
        if exact_vals:
            return float(np.nanmean(np.asarray(exact_vals, dtype=float)))
        if proxy_vals:
            # NorXfer generic percentile slots may not declare the configured percentile.
            # Highest percentile value is the best available LA10 proxy in that case.
            return float(np.nanmax(np.asarray(proxy_vals, dtype=float)))
        return None

    def _interval_constant_segments(self, dataset: KitDataset, attr: str) -> tuple[np.ndarray, np.ndarray]:
        xs: list[float] = []
        ys: list[float] = []
        for rec in dataset.records:
            value = getattr(rec, attr, None)
            if value is None:
                continue
            try:
                fv = float(value)
            except Exception:
                continue
            if not np.isfinite(fv):
                continue
            xs.extend([rec.start_ts, rec.end_ts, float("nan")])
            ys.extend([fv, fv, float("nan")])
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)

    def _clear_spectrogram_items(self) -> None:
        self._clear_spectrogram_detail_items()
        for item in self._spectrogram_items:
            try:
                self.spectro_plot.removeItem(item)
            except Exception:
                pass
        self._spectrogram_items.clear()
        self._spectrogram_visible_levels = None

    def _clear_spectrogram_detail_items(self) -> None:
        for item in getattr(self, "_spectrogram_detail_items", []):
            try:
                self.spectro_plot.removeItem(item)
            except Exception:
                pass
        self._spectrogram_detail_items.clear()
        for item in getattr(self, "_spectrogram_items", []):
            try:
                item.setOpacity(1.0)
            except Exception:
                pass

    def _make_spectrogram_image_item(
        self,
        image_db: np.ndarray,
        x_start_ts: float,
        x_end_ts: float,
        fmin: float,
        fmax: float,
        levels: tuple[float, float],
        opacity: float = 1.0,
        z_value: float = -5.0,
        upscale_time_cols: int | None = None,
        smooth_passes: int = 0,
    ) -> pg.ImageItem:
        display_img = self._prepare_spectrogram_display_image(
            image_db,
            fmin=fmin,
            fmax=fmax,
            upscale_time_cols=upscale_time_cols,
            smooth_passes=smooth_passes,
        )
        # Frequency bins are stored low->high. Do not flip vertically so low frequencies stay at the bottom.
        img_item = pg.ImageItem(display_img, autoLevels=False)
        img_item.setLookupTable(self._spectro_lut)
        img_item.setLevels(levels)
        try:
            img_item.setAutoDownsample(True)
        except Exception:
            pass
        try:
            img_item.setOpts(axisOrder="row-major")
        except Exception:
            pass
        img_item.setOpacity(opacity)
        img_item.setZValue(z_value)
        width = max(0.001, x_end_ts - x_start_ts)
        y0, y1 = self._spectrogram_display_y_bounds(fmin, fmax)
        img_item.setRect(QRectF(x_start_ts, y0, width, max(1e-6, y1 - y0)))
        return img_item

    def _prepare_spectrogram_display_image(
        self,
        image_db: np.ndarray,
        fmin: float,
        fmax: float,
        upscale_time_cols: int | None = None,
        smooth_passes: int = 0,
    ) -> np.ndarray:
        arr = np.asarray(image_db, dtype=np.float32)
        if arr.ndim != 2 or arr.size == 0:
            return arr

        out = arr
        out = self._remap_spectrogram_frequency_scale(out, fmin=fmin, fmax=fmax)
        if upscale_time_cols is not None and upscale_time_cols > out.shape[1]:
            # Moderate "4k-like" display upscaling in time and, when coarse, in frequency.
            target_t = min(max(int(upscale_time_cols), out.shape[1]), max(out.shape[1] * 6, out.shape[1]))
            out = self._resample_axis_linear(out, axis=1, new_size=target_t)

            if out.shape[0] < 1400:
                target_f = min(out.shape[0] * 2, 2200)
                if target_f > out.shape[0]:
                    out = self._resample_axis_linear(out, axis=0, new_size=target_f)

        if smooth_passes > 0 and out.size:
            out = self._smooth_spectrogram_image(out, passes=smooth_passes)

        return out

    def _spectrogram_scale_mode_key(self) -> str:
        return (self._spectrogram_freq_scale_mode or "Extended Log").strip().lower()

    def _freq_to_display_coord(self, freq_hz: np.ndarray | float, fmin: float, fmax: float) -> np.ndarray | float:
        mode = self._spectrogram_scale_mode_key()
        f0 = max(1.0, float(fmin))
        f1 = max(f0 + 1.0, float(fmax))
        if mode == "linear":
            if isinstance(freq_hz, np.ndarray):
                return np.asarray(freq_hz, dtype=np.float32)
            return float(freq_hz)
        if isinstance(freq_hz, np.ndarray):
            f = np.clip(np.asarray(freq_hz, dtype=np.float32), f0, f1)
            norm = (np.log10(f) - np.log10(f0)) / max(1e-6, (np.log10(f1) - np.log10(f0)))
            if mode == "extended log":
                norm = np.power(np.clip(norm, 0.0, 1.0), 0.72)
            return norm.astype(np.float32)
        f = float(np.clip(freq_hz, f0, f1))
        norm = (np.log10(f) - np.log10(f0)) / max(1e-6, (np.log10(f1) - np.log10(f0)))
        if mode == "extended log":
            norm = float(np.power(max(0.0, min(1.0, norm)), 0.72))
        return float(norm)

    def _display_coord_to_freq(self, coord: np.ndarray, fmin: float, fmax: float) -> np.ndarray:
        mode = self._spectrogram_scale_mode_key()
        f0 = max(1.0, float(fmin))
        f1 = max(f0 + 1.0, float(fmax))
        c = np.clip(np.asarray(coord, dtype=np.float32), 0.0, 1.0)
        if mode == "extended log":
            c = np.power(c, 1.0 / 0.72)
        if mode in {"log", "extended log"}:
            return np.power(10.0, np.log10(f0) + c * (np.log10(f1) - np.log10(f0))).astype(np.float32)
        return (f0 + c * (f1 - f0)).astype(np.float32)

    def _spectrogram_display_y_bounds(self, fmin: float, fmax: float) -> tuple[float, float]:
        mode = self._spectrogram_scale_mode_key()
        if mode == "linear":
            return (float(fmin), float(fmax))
        return (0.0, 1.0)

    def _remap_spectrogram_frequency_scale(self, arr: np.ndarray, fmin: float, fmax: float) -> np.ndarray:
        mode = self._spectrogram_scale_mode_key()
        src = np.asarray(arr, dtype=np.float32)
        if src.ndim != 2 or src.size == 0 or mode == "linear" or src.shape[0] < 4:
            return src
        rows = int(src.shape[0])
        target_rows = rows if rows >= 800 else min(1600, rows * 2)
        src_pos = np.linspace(0.0, 1.0, rows, dtype=np.float32)
        dst_pos = np.linspace(0.0, 1.0, target_rows, dtype=np.float32)
        dst_freqs = self._display_coord_to_freq(dst_pos, fmin=fmin, fmax=fmax)
        src_freqs = np.linspace(max(1.0, float(fmin)), max(float(fmax), float(fmin) + 1.0), rows, dtype=np.float32)
        src_idx = np.interp(dst_freqs, src_freqs, np.linspace(0.0, rows - 1.0, rows, dtype=np.float32)).astype(np.float32)
        i0 = np.floor(src_idx).astype(np.int32)
        i1 = np.clip(i0 + 1, 0, rows - 1)
        w1 = (src_idx - i0).astype(np.float32)
        w0 = (1.0 - w1).astype(np.float32)
        return (src[i0, :] * w0[:, None]) + (src[i1, :] * w1[:, None])

    def _update_spectrogram_axis_ticks(self, fmin: float, fmax: float) -> None:
        self._spectrogram_display_freq_range_hz = (float(fmin), float(fmax))
        y0, y1 = self._spectrogram_display_y_bounds(fmin, fmax)
        self._spectrogram_display_y_range = (float(y0), float(y1))
        axis = self.spectro_plot.getPlotItem().getAxis("left")
        if self._spectrogram_scale_mode_key() == "linear":
            axis.setLabel("Frequency", units="Hz")
            axis.setTicks(None)
            return
        tick_freqs = [10, 20, 30, 50, 70, 100, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 8000, 10000]
        ticks = []
        for hz in tick_freqs:
            if hz < fmin or hz > fmax:
                continue
            pos = float(self._freq_to_display_coord(float(hz), fmin, fmax))
            if hz >= 1000:
                label = f"{hz/1000:g}k"
            else:
                label = str(int(hz))
            ticks.append((pos, label))
        axis.setLabel("Frequency", units="Hz")
        if ticks:
            axis.setTicks([ticks])

    def _resample_axis_linear(self, arr: np.ndarray, axis: int, new_size: int) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float32)
        old_size = arr.shape[axis]
        if new_size <= 1 or old_size <= 1 or new_size == old_size:
            return arr

        x_new = np.linspace(0.0, float(old_size - 1), int(new_size), dtype=np.float32)
        i0 = np.floor(x_new).astype(np.int32)
        i1 = np.clip(i0 + 1, 0, old_size - 1)
        w1 = (x_new - i0).astype(np.float32)
        w0 = (1.0 - w1).astype(np.float32)

        if axis == 1:
            return (arr[:, i0] * w0[None, :]) + (arr[:, i1] * w1[None, :])
        if axis == 0:
            return (arr[i0, :] * w0[:, None]) + (arr[i1, :] * w1[:, None])
        raise ValueError("axis must be 0 or 1")

    def _smooth_spectrogram_image(self, arr: np.ndarray, passes: int = 1) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float32).copy()
        for _ in range(max(1, passes)):
            if out.shape[1] > 2:
                t = out.copy()
                out[:, 1:-1] = 0.25 * t[:, :-2] + 0.5 * t[:, 1:-1] + 0.25 * t[:, 2:]
            if out.shape[0] > 2:
                t = out.copy()
                out[1:-1, :] = 0.2 * t[:-2, :] + 0.6 * t[1:-1, :] + 0.2 * t[2:, :]
        return out

    def _spectrogram_visible_record_indexes(self, dataset: KitDataset, x0: float, x1: float) -> list[int]:
        x_lo, x_hi = (x0, x1) if x0 <= x1 else (x1, x0)
        out: list[int] = []
        for idx, rec in enumerate(dataset.records):
            if rec.end_ts < x_lo:
                continue
            if rec.start_ts > x_hi:
                break
            out.append(idx)
        return out

    def _compute_spectrogram_levels_for_view(
        self,
        dataset: KitDataset,
        x0: float,
        x1: float,
        detail_tiles: list[object] | None = None,
    ) -> tuple[float, float]:
        sample_arrays: list[np.ndarray] = []
        source_tiles = detail_tiles if detail_tiles else None
        if source_tiles:
            for tile in source_tiles:
                arr = getattr(tile, "image_db", None)
                if isinstance(arr, np.ndarray) and arr.size:
                    sample_arrays.append(arr)
        else:
            for tile in dataset.spectrogram_tiles:
                if tile.x_end_ts < min(x0, x1) or tile.x_start_ts > max(x0, x1):
                    continue
                if tile.image_db.size:
                    sample_arrays.append(tile.image_db)

        if not sample_arrays:
            base = dataset.spectrogram_levels or (0.0, 1.0)
            return (float(base[0]), float(base[1]))

        samples: list[np.ndarray] = []
        for arr in sample_arrays[:64]:
            flat = np.asarray(arr, dtype=np.float32).ravel()
            if flat.size <= 0:
                continue
            stride = max(1, flat.size // 2048)
            samples.append(flat[::stride])
        if not samples:
            base = dataset.spectrogram_levels or (0.0, 1.0)
            return (float(base[0]), float(base[1]))

        vals = np.concatenate(samples)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            base = dataset.spectrogram_levels or (0.0, 1.0)
            return (float(base[0]), float(base[1]))

        span_s = abs(x1 - x0)
        low_pct = 5.0 if span_s > 7200 else 4.0
        hi_pct = 99.0 if span_s > 7200 else 99.4
        lo = float(np.percentile(vals, low_pct))
        hi = float(np.percentile(vals, hi_pct))
        if not np.isfinite(lo) or not np.isfinite(hi):
            base = dataset.spectrogram_levels or (0.0, 1.0)
            return (float(base[0]), float(base[1]))
        if hi <= lo:
            hi = lo + 1.0

        # Keep a pleasant contrast window and avoid over-flattening on quiet segments.
        dyn = hi - lo
        target_max_dyn = 78.0 if span_s <= 900 else 86.0
        target_min_dyn = 22.0
        if dyn > target_max_dyn:
            lo = hi - target_max_dyn
        elif dyn < target_min_dyn:
            lo = hi - target_min_dyn

        global_lo, global_hi = dataset.spectrogram_levels
        lo = max(float(global_lo) - 18.0, lo)
        hi = min(float(global_hi) + 10.0, hi)
        if hi <= lo:
            hi = lo + 1.0
        return (lo, hi)

    def _apply_spectrogram_levels(self, levels: tuple[float, float]) -> None:
        self._spectrogram_visible_levels = (float(levels[0]), float(levels[1]))
        for item in [*self._spectrogram_items, *self._spectrogram_detail_items]:
            try:
                item.setLevels(self._spectrogram_visible_levels)
            except Exception:
                pass
        self._update_spectrogram_color_key()
        self._refresh_spectrogram_settings_label()

    def _detail_spectrogram_params_for_span(self, visible_span_s: float) -> tuple[int, int] | None:
        if visible_span_s > 4.0 * 3600.0:
            return None
        if visible_span_s > 2.0 * 3600.0:
            return (48, 2048)
        if visible_span_s > 45.0 * 60.0:
            return (120, 4096)
        if visible_span_s > 12.0 * 60.0:
            return (240, 4096)
        if visible_span_s > 2.0 * 60.0:
            return (420, 8192)
        return (900, 8192)

    def _trim_spectrogram_detail_cache(self, max_entries: int = 96) -> None:
        while len(self._spectrogram_detail_cache) > max_entries:
            try:
                oldest_key = next(iter(self._spectrogram_detail_cache))
            except StopIteration:
                break
            self._spectrogram_detail_cache.pop(oldest_key, None)

    def _spectrogram_tile_display_x_bounds(
        self,
        tile_x0: float,
        tile_x1: float,
        next_tile_x0: float | None = None,
        visible_span_s: float | None = None,
    ) -> tuple[float, float]:
        x0 = float(tile_x0)
        x1 = float(tile_x1)
        if x1 <= x0:
            x1 = x0 + 0.001
        # Close tiny stitching/rounding seams while preserving genuine survey gaps.
        if next_tile_x0 is not None:
            gap = float(next_tile_x0) - x1
            if -0.5 <= gap <= 1.5:
                x1 = max(x1, float(next_tile_x0))
        span = max(0.001, x1 - x0)
        seam_pad = min(0.20, span * 0.0025)
        if visible_span_s is not None:
            seam_pad = min(max(0.005, float(visible_span_s) / max(8000.0, self.spectro_plot.viewport().width() * 6.0)), 0.25)
        return x0, x1 + seam_pad

    def _refresh_spectrogram_detail_for_view(self) -> None:
        dataset = self.dataset
        if dataset is None:
            return
        if not dataset.spectrogram_tiles:
            return

        try:
            x0, x1 = [float(v) for v in self.waveform_plot.viewRange()[0]]
        except Exception:
            x0, x1 = dataset.start_ts, dataset.end_ts
        x0 = max(dataset.start_ts, min(x0, dataset.end_ts))
        x1 = max(dataset.start_ts, min(x1, dataset.end_ts))
        if x1 <= x0:
            x1 = min(dataset.end_ts, x0 + 1.0)
        visible_span_s = x1 - x0

        detail_params = self._detail_spectrogram_params_for_span(visible_span_s)
        visible_idxs = self._spectrogram_visible_record_indexes(dataset, x0, x1)
        if detail_params is None or not visible_idxs:
            self._detail_pending_recompute = False
            self._clear_spectrogram_detail_items()
            self._set_detail_compute_status("Overview")
            self._apply_spectrogram_levels(self._compute_spectrogram_levels_for_view(dataset, x0, x1))
            return

        # Limit work on large visible windows; keep the UI responsive.
        if len(visible_idxs) > 72:
            visible_idxs = visible_idxs[:72]

        cols_per_5min, fft_size = detail_params
        expected_rate = next((r.wav_sample_rate for r in dataset.records if r.wav_sample_rate), None)
        base_freq = dataset.freq_axis_hz
        fmin = float(np.nanmin(base_freq)) if base_freq.size else 0.0
        fmax = float(np.nanmax(base_freq)) if base_freq.size else 1.0
        if fmax <= fmin:
            fmax = fmin + 1.0

        detail_tiles: list[object] = []
        missing_idxs: list[int] = []
        built_any = False
        for idx in visible_idxs:
            rec = dataset.records[idx]
            if not rec.wav_path:
                continue
            key = (idx, cols_per_5min, fft_size)
            cached = self._spectrogram_detail_cache.get(key)
            if cached is None:
                missing_idxs.append(idx)
                continue
            tile, tile_freq = cached
            if tile is None:
                continue
            if tile_freq is not None and isinstance(tile_freq, np.ndarray) and tile_freq.size:
                tfmin = float(np.nanmin(tile_freq))
                tfmax = float(np.nanmax(tile_freq))
                if np.isfinite(tfmin) and np.isfinite(tfmax) and tfmax > tfmin:
                    fmin, fmax = tfmin, tfmax
            detail_tiles.append(tile)
            built_any = True

        if missing_idxs:
            # Build a small batch in the background and progressively refine the visible view.
            batch = missing_idxs[: max(1, self._detail_batch_size)]
            if len(missing_idxs) > len(batch):
                self._detail_pending_recompute = True
            self._start_detail_compute_job(
                idxs=batch,
                cols_per_5min=cols_per_5min,
                fft_size=fft_size,
                expected_rate=expected_rate,
            )

        self._clear_spectrogram_detail_items()
        if not built_any:
            self._set_detail_compute_status("Refining")
            self._apply_spectrogram_levels(self._compute_spectrogram_levels_for_view(dataset, x0, x1))
            return

        levels = self._compute_spectrogram_levels_for_view(dataset, x0, x1, detail_tiles=detail_tiles)
        for item in self._spectrogram_items:
            try:
                item.setOpacity(0.38)
                item.setLevels(levels)
            except Exception:
                pass

        plot_px_w = max(1, int(self.spectro_plot.viewport().width()))
        sec_per_px = max(1e-3, visible_span_s / max(1, plot_px_w))

        for i, tile in enumerate(detail_tiles):
            arr = getattr(tile, "image_db", None)
            if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.size == 0:
                continue
            tile_x0 = float(getattr(tile, "x_start_ts"))
            tile_x1 = float(getattr(tile, "x_end_ts"))
            next_x0 = None
            if i + 1 < len(detail_tiles):
                try:
                    next_x0 = float(getattr(detail_tiles[i + 1], "x_start_ts"))
                except Exception:
                    next_x0 = None
            disp_x0, disp_x1 = self._spectrogram_tile_display_x_bounds(tile_x0, tile_x1, next_tile_x0=next_x0, visible_span_s=visible_span_s)
            tile_span_s = max(0.1, tile_x1 - tile_x0)
            desired_cols = int(np.ceil((tile_span_s / sec_per_px) * 1.35))
            desired_cols = max(arr.shape[1], min(desired_cols, arr.shape[1] * 6))
            img_item = self._make_spectrogram_image_item(
                arr,
                disp_x0,
                disp_x1,
                fmin=fmin,
                fmax=fmax,
                levels=levels,
                opacity=0.96,
                z_value=-1.0,
                upscale_time_cols=desired_cols,
                smooth_passes=1,
            )
            self.spectro_plot.addItem(img_item)
            self._spectrogram_detail_items.append(img_item)

        self._apply_spectrogram_levels(levels)
        if not missing_idxs and not self._detail_job_active:
            self._set_detail_compute_status("Ready")

    def _render_spectrogram(self, dataset: KitDataset) -> None:
        self._clear_spectrogram_items()
        if not dataset.spectrogram_tiles:
            self.spectro_plot.setTitle("No spectrogram tiles available")
            self._set_detail_compute_status("No data")
            return

        freq_axis = dataset.freq_axis_hz
        fmin = float(np.nanmin(freq_axis)) if freq_axis.size else 0.0
        fmax = float(np.nanmax(freq_axis)) if freq_axis.size else 1.0
        if fmax <= fmin:
            fmax = fmin + 1.0
        level_lo, level_hi = dataset.spectrogram_levels
        if (level_hi - level_lo) > 85.0:
            level_lo = level_hi - 85.0
        overview_levels = (float(level_lo), float(level_hi))

        spec_tiles = dataset.spectrogram_tiles
        for i, tile in enumerate(spec_tiles):
            img_arr = tile.image_db
            if img_arr.ndim != 2 or img_arr.size == 0:
                continue
            next_x0 = float(spec_tiles[i + 1].x_start_ts) if (i + 1) < len(spec_tiles) else None
            disp_x0, disp_x1 = self._spectrogram_tile_display_x_bounds(
                tile.x_start_ts,
                tile.x_end_ts,
                next_tile_x0=next_x0,
                visible_span_s=max(1.0, dataset.duration_s),
            )
            img_item = self._make_spectrogram_image_item(
                img_arr,
                disp_x0,
                disp_x1,
                fmin=fmin,
                fmax=fmax,
                levels=overview_levels,
                opacity=1.0,
                z_value=-5.0,
                upscale_time_cols=(img_arr.shape[1] * 2 if img_arr.shape[1] < 64 else None),
                smooth_passes=(1 if img_arr.shape[1] < 96 else 0),
            )
            self.spectro_plot.addItem(img_item)
            self._spectrogram_items.append(img_item)

        low_freq = max(10.0, fmin) if fmax > 100 else fmin
        top_freq = min(fmax, 6000.0) if fmax > 100 else fmax
        if top_freq <= low_freq:
            low_freq = fmin
        self._update_spectrogram_axis_ticks(low_freq, top_freq)
        y0, y1 = self._spectrogram_display_y_bounds(low_freq, top_freq)
        self.spectro_plot.setYRange(y0, y1, padding=0.01)
        self._spectrogram_visible_levels = overview_levels
        self._update_spectrogram_color_key()
        self._refresh_spectrogram_settings_label()
        self.spectro_plot.setTitle("Spectrogram")
        self._set_detail_compute_status("Overview")
        self._schedule_spectrogram_refresh()

    def _populate_anomaly_table(self, dataset: KitDataset) -> None:
        laeq = np.asarray([np.nan if r.laeq is None else r.laeq for r in dataset.records], dtype=float)
        lafmax = np.asarray([np.nan if r.lafmax is None else r.lafmax for r in dataset.records], dtype=float)
        la90 = np.asarray([np.nan if r.la90 is None else r.la90 for r in dataset.records], dtype=float)
        delta = lafmax - laeq

        z_laeq = self._nan_zscore(laeq)
        z_lafmax = self._nan_zscore(lafmax)
        z_la90 = self._nan_zscore(la90)
        z_delta = self._nan_zscore(delta)

        rows: list[tuple[float, int, str]] = []
        for idx, rec in enumerate(dataset.records):
            scores = {
                "LAeq": abs(z_laeq[idx]) if np.isfinite(z_laeq[idx]) else 0.0,
                "LAFmax": abs(z_lafmax[idx]) if np.isfinite(z_lafmax[idx]) else 0.0,
                "LA90": abs(z_la90[idx]) if np.isfinite(z_la90[idx]) else 0.0,
                "Spread": abs(z_delta[idx]) if np.isfinite(z_delta[idx]) else 0.0,
            }
            reason, score = max(scores.items(), key=lambda item: item[1])
            rows.append((score, idx, reason))

        rows.sort(key=lambda item: item[0], reverse=True)
        top_rows = rows[: min(80, len(rows))]
        self._anomaly_row_record_indexes = [int(rec_idx) for _score, rec_idx, _reason in top_rows]

        self.anomaly_table.setRowCount(len(top_rows))
        for row_idx, (score, rec_idx, reason) in enumerate(top_rows):
            rec = dataset.records[rec_idx]
            delta_val = (rec.lafmax - rec.laeq) if (rec.lafmax is not None and rec.laeq is not None) else None
            values = [
                datetime.fromtimestamp(rec.start_ts).strftime("%m-%d %H:%M"),
                self._fmt_db(rec.laeq),
                self._fmt_db(rec.lafmax),
                self._fmt_db(rec.la90),
                self._fmt_db(delta_val),
                f"{reason} ({score:.1f} sd)",
            ]
            for col_idx, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col_idx == 0:
                    item.setData(Qt.ItemDataRole.UserRole, rec_idx)
                self.anomaly_table.setItem(row_idx, col_idx, item)

        self.anomaly_table.resizeRowsToContents()

    def _fmt_db(self, value: float | None) -> str:
        if value is None or not np.isfinite(value):
            return "-"
        return f"{value:.1f}"

    def _compact_text(self, text: str, max_len: int = 72) -> str:
        if len(text) <= max_len:
            return text
        if max_len < 10:
            return text[:max_len]
        head = max(4, (max_len - 1) // 2 - 2)
        tail = max(4, max_len - head - 1)
        return f"{text[:head]}…{text[-tail:]}"

    def _nan_zscore(self, values: np.ndarray) -> np.ndarray:
        out = np.full(values.shape, np.nan, dtype=float)
        mask = np.isfinite(values)
        if mask.sum() < 2:
            return out
        subset = values[mask]
        mean = float(np.mean(subset))
        std = float(np.std(subset))
        if std < 1e-9:
            out[mask] = 0.0
            return out
        out[mask] = (subset - mean) / std
        return out

    @Slot(int, int)
    def _on_anomaly_double_clicked(self, row: int, _col: int) -> None:
        if self.dataset is None:
            return
        item = self.anomaly_table.item(row, 0)
        if item is None:
            return
        rec_idx = item.data(Qt.ItemDataRole.UserRole)
        if rec_idx is None:
            return
        rec = self.dataset.records[int(rec_idx)]
        self._set_selection_region(rec.start_ts, min(rec.end_ts, rec.start_ts + min(30.0, rec.duration_s)))
        self._set_playhead_ts(rec.start_ts)
        self.player.seek_to_ts(rec.start_ts, auto_play=False)
        self._center_on_time(rec.start_ts, window_seconds=1800.0)
        self._set_quick_status(f"Anomaly jump: {rec.start_dt:%Y-%m-%d %H:%M}")

    @Slot(float)
    def _on_plot_hover(self, ts: float) -> None:
        now = time.monotonic()
        prev_ts = self._hover_ts
        self._hover_ts = ts
        if prev_ts is not None and abs(ts - prev_ts) < 0.05 and (now - self._last_hover_ui_update_monotonic) < 0.012:
            return
        self._last_hover_ui_update_monotonic = now
        self.cursor_line_wave.setPos(ts)
        self.cursor_line_top.setPos(ts)
        self.cursor_line_bottom.setPos(ts)
        self.cursor_line_wave.show()
        self.cursor_line_top.show()
        self.cursor_line_bottom.show()
        self.timecode_cursor_value.setText(self._format_abs_ts(ts))
        self._update_cursor_readout(ts)

    @Slot(float)
    def _on_spectrogram_double_click(self, ts: float) -> None:
        if self.dataset is None:
            return
        self._set_playhead_ts(ts)
        self.player.seek_to_ts(ts, auto_play=False)

    def _set_playhead_ts(self, ts: float) -> None:
        self._playhead_ts = ts
        self.playhead_line_wave.setPos(ts)
        self.playhead_line_top.setPos(ts)
        self.playhead_line_bottom.setPos(ts)
        self.playhead_line_wave.show()
        self.playhead_line_top.show()
        self.playhead_line_bottom.show()
        self.timecode_playhead_value.setText(self._format_abs_ts(ts))
        self._update_cursor_readout(ts, playhead=True)
        if self.player.is_playing():
            self._set_audio_level_target(self._estimate_audio_level_at_ts(ts))
        else:
            self._set_audio_level_target(self._estimate_audio_level_at_ts(ts) * 0.35)
        self._maybe_follow_playhead(ts)
        self._enforce_loop_if_needed(ts)

    def _enforce_loop_if_needed(self, ts: float) -> None:
        if not self.loop_button.isChecked():
            return
        if not self._selection_visible:
            return
        if not self.player.is_playing():
            return
        start_ts, end_ts = self._get_selection_region()
        if ts < end_ts:
            return
        now = time.monotonic()
        if (now - self._last_loop_jump_monotonic) < 0.12:
            return
        self._last_loop_jump_monotonic = now
        self.player.seek_to_ts(start_ts, auto_play=True)

    def _update_cursor_readout(self, ts: float, playhead: bool = False) -> None:
        dataset = self.dataset
        if dataset is None or not dataset.records:
            return
        rec_idx = dataset.nearest_interval_index(ts)
        if rec_idx is None:
            return
        rec = dataset.records[rec_idx]
        stamp = datetime.fromtimestamp(ts)
        tag = "Playhead" if playhead else "Cursor"
        self.cursor_time_label.setText(f"{tag}: {stamp:%Y-%m-%d %H:%M:%S}")
        la10_val = self._record_la10(rec)
        delta_val = (rec.lafmax - rec.laeq) if (rec.lafmax is not None and rec.laeq is not None) else None
        self.cursor_metric_laeq.setText(f"LAeq {self._fmt_db(rec.laeq)} dB")
        self.cursor_metric_lafmax.setText(f"LAFmax {self._fmt_db(rec.lafmax)} dB")
        self.cursor_metric_la10.setText(f"LA10 {self._fmt_db(la10_val)} dB")
        self.cursor_metric_la90.setText(f"LA90 {self._fmt_db(rec.la90)} dB")
        self.cursor_metric_delta.setText(f"\u0394 {self._fmt_db(delta_val)} dB")

        nbf_short = self._compact_text(rec.nbf_name, max_len=62)
        self.cursor_file_label.setText(f"NBF: {nbf_short}")
        self.cursor_file_label.setToolTip(str(rec.nbf_path))

        if rec.wav_path:
            wav_name = self._compact_text(rec.wav_path.name, max_len=62)
            self.cursor_audio_label.setText(f"WAV: {wav_name}")
            self.cursor_audio_label.setToolTip(str(rec.wav_path))
        else:
            self.cursor_audio_label.setText("WAV: (no audio)")
            self.cursor_audio_label.setToolTip("")

        self._last_cursor_summary_text = "\n".join(
            [
                f"{tag}: {stamp:%Y-%m-%d %H:%M:%S}",
                f"LAeq {self._fmt_db(rec.laeq)} dB | LA10 {self._fmt_db(la10_val)} dB | "
                f"LA90 {self._fmt_db(rec.la90)} dB | LAFmax {self._fmt_db(rec.lafmax)} dB | "
                f"Δ {self._fmt_db(delta_val)} dB",
                f"NBF: {rec.nbf_name}",
                f"WAV: {str(rec.wav_path) if rec.wav_path else '(no audio)'}",
            ]
        )

    def _center_on_time(self, ts: float, window_seconds: float) -> None:
        half = window_seconds / 2.0
        self._animate_xrange_to(ts - half, ts + half)

    @Slot(float, float, bool)
    def _on_player_buffer_window_changed(self, start_ts: float, end_ts: float, active: bool) -> None:
        if not active or end_ts <= start_ts:
            for region in (getattr(self, "buffer_region_wave", None), getattr(self, "buffer_region_top", None), getattr(self, "buffer_region_bottom", None)):
                if region is not None:
                    region.hide()
            self._buffer_start_ts = None
            self._buffer_end_ts = None
            return
        self._buffer_start_ts = float(start_ts)
        self._buffer_end_ts = float(end_ts)
        for region in (self.buffer_region_wave, self.buffer_region_top, self.buffer_region_bottom):
            try:
                region.setRegion((self._buffer_start_ts, self._buffer_end_ts))
                region.show()
            except Exception:
                pass

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        try:
            self.player.stop()
        except Exception:
            pass
        self._cancel_detail_job(wait_ms=250)
        if self._detail_thread is not None and self._detail_thread.isRunning():
            self._detail_thread.wait(2000)
        if self._load_thread is not None and self._load_thread.isRunning():
            self._load_thread.quit()
            self._load_thread.wait(3000)
        super().closeEvent(event)
