from __future__ import annotations

import math
import random

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget


class SpectraSplashScreen(QWidget):
    """Frameless branded splash with procedural artwork and animated loading bar."""

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.SplashScreen
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._progress = 0.0
        self._target_progress = 0.0
        self._phase = 0.0
        self._left_art = self._build_left_art_pixmap()
        self._version_text = "Alpha v0.1.0"
        self._status_text = "Initializing..."

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._tick_anim)
        self._anim_timer.start()

        self.resize(960, 540)
        self._center_on_primary_screen()

    def _center_on_primary_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.move(geo.center().x() - self.width() // 2, geo.center().y() - self.height() // 2)

    def set_progress(self, value: float) -> None:
        self._target_progress = max(0.0, min(1.0, float(value)))
        self.update()

    def set_status(self, text: str) -> None:
        self._status_text = (text or "").strip() or "Loading..."
        self.update()

    def finish(self) -> None:
        self._anim_timer.stop()
        self.close()

    def _tick_anim(self) -> None:
        self._phase = (self._phase + 0.0125) % 1.0
        if self._target_progress > self._progress:
            self._progress += (self._target_progress - self._progress) * 0.09
        else:
            # gentle drift in indeterminate mode
            self._progress += (self._target_progress - self._progress) * 0.04
        if abs(self._target_progress - self._progress) < 0.001:
            self._progress = self._target_progress
        self.update()

    def _build_left_art_pixmap(self) -> QPixmap:
        # "4K" procedural abstract image, downsampled into the left half at paint time.
        w, h = 3840, 2160
        img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(QColor("#0b0d12"))

        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        bg = QLinearGradient(0, 0, w, h)
        bg.setColorAt(0.0, QColor("#0c1017"))
        bg.setColorAt(0.5, QColor("#11121a"))
        bg.setColorAt(1.0, QColor("#0d1118"))
        p.fillRect(0, 0, w, h, bg)

        # Large blurred patches (simulated using radial gradients).
        patches = [
            (0.24, 0.28, 0.42, QColor(130, 88, 255, 60)),
            (0.68, 0.30, 0.36, QColor(36, 217, 214, 48)),
            (0.46, 0.72, 0.50, QColor(100, 70, 220, 40)),
            (0.18, 0.82, 0.34, QColor(42, 190, 210, 34)),
        ]
        for cxn, cyn, rn, col in patches:
            cx = cxn * w
            cy = cyn * h
            r = rn * min(w, h)
            g = QRadialGradient(cx, cy, r)
            c0 = QColor(col)
            c1 = QColor(col)
            c2 = QColor(col)
            c0.setAlpha(int(col.alpha() * 1.0))
            c1.setAlpha(int(col.alpha() * 0.38))
            c2.setAlpha(0)
            g.setColorAt(0.0, c0)
            g.setColorAt(0.55, c1)
            g.setColorAt(1.0, c2)
            p.fillRect(0, 0, w, h, g)

        rng = random.Random(7)
        # Fine contour lines / flowing ribbons
        for i in range(18):
            hue = 250 if i % 2 == 0 else 185
            col = QColor.fromHsv(hue, 120 + (i * 3) % 50, 255, 22 + (i % 4) * 6)
            pen = QPen(col, 2.0 + (i % 3) * 0.7)
            p.setPen(pen)
            path = QPainterPath()
            y0 = h * (0.08 + i * 0.045) + rng.uniform(-20, 20)
            path.moveTo(-80, y0)
            for x in range(0, w + 200, 220):
                xn = x / float(w)
                amp = 40 + 26 * math.sin((i + 1) * 0.37)
                y = y0 + math.sin(xn * 8.2 + i * 0.55) * amp + math.cos(xn * 3.3 + i * 0.2) * 18
                path.quadTo(x - 70, y + rng.uniform(-18, 18), x, y)
            p.drawPath(path)

        # Vertical spectral bars / micro texture
        for _ in range(220):
            x = rng.randint(0, w - 8)
            y = rng.randint(0, h - 120)
            hh = rng.randint(40, 320)
            ww = rng.randint(1, 4)
            col = QColor(150, 170, 255, rng.randint(8, 22))
            if rng.random() > 0.55:
                col = QColor(80, 220, 220, rng.randint(8, 18))
            p.fillRect(x, y, ww, hh, col)

        # Sheen overlay
        sheen = QLinearGradient(w * 0.08, 0, w * 0.75, h)
        sheen.setColorAt(0.0, QColor(255, 255, 255, 0))
        sheen.setColorAt(0.42, QColor(255, 255, 255, 10))
        sheen.setColorAt(0.55, QColor(255, 255, 255, 22))
        sheen.setColorAt(0.68, QColor(255, 255, 255, 8))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillRect(0, 0, w, h, sheen)

        p.end()
        return QPixmap.fromImage(img)

    def paintEvent(self, event) -> None:  # noqa: N802
        _ = event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        outer = self.rect().adjusted(10, 10, -10, -10)
        # shadow
        for i, alpha in enumerate((52, 26, 12)):
            r = outer.adjusted(-i * 4, -i * 4, i * 4, i * 4)
            sp = QPainterPath()
            sp.addRoundedRect(QRectF(r), 22 + i * 2, 22 + i * 2)
            p.fillPath(sp, QColor(0, 0, 0, alpha))

        card = QRectF(outer)
        clip = QPainterPath()
        clip.addRoundedRect(card, 20, 20)

        base = QLinearGradient(card.topLeft(), card.bottomRight())
        base.setColorAt(0.0, QColor("#202327"))
        base.setColorAt(0.55, QColor("#1b1d23"))
        base.setColorAt(1.0, QColor("#171a1f"))
        p.fillPath(clip, base)

        # subtle purple/teal soft glows across whole card
        for cxn, cyn, rn, col in (
            (0.20, 0.22, 0.32, QColor(141, 95, 255, 24)),
            (0.80, 0.25, 0.26, QColor(52, 214, 220, 20)),
            (0.62, 0.78, 0.30, QColor(122, 86, 255, 16)),
        ):
            cx = card.left() + cxn * card.width()
            cy = card.top() + cyn * card.height()
            rg = QRadialGradient(cx, cy, rn * min(card.width(), card.height()))
            c0 = QColor(col)
            c1 = QColor(col)
            c0.setAlpha(col.alpha())
            c1.setAlpha(0)
            rg.setColorAt(0.0, c0)
            rg.setColorAt(1.0, c1)
            p.fillPath(clip, rg)

        p.save()
        p.setClipPath(clip)
        inner = card.adjusted(1, 1, -1, -1)
        left = QRectF(inner.left(), inner.top(), inner.width() * 0.52, inner.height())
        right = QRectF(left.right(), inner.top(), inner.width() - left.width(), inner.height())

        # Left art panel
        p.drawPixmap(left.toRect(), self._left_art)
        left_overlay = QLinearGradient(left.topLeft(), left.bottomRight())
        left_overlay.setColorAt(0.0, QColor(5, 7, 12, 25))
        left_overlay.setColorAt(0.45, QColor(10, 14, 20, 0))
        left_overlay.setColorAt(1.0, QColor(6, 8, 13, 34))
        p.fillRect(left, left_overlay)

        # Right panel subtle background and divider
        right_bg = QLinearGradient(right.topLeft(), right.bottomLeft())
        right_bg.setColorAt(0.0, QColor("#1d2026"))
        right_bg.setColorAt(1.0, QColor("#191c22"))
        p.fillRect(right, right_bg)
        p.fillRect(QRectF(left.right() - 1, inner.top() + 18, 1.0, inner.height() - 36), QColor(255, 255, 255, 16))

        sheen = QLinearGradient(right.left() + right.width() * (0.35 + 0.45 * self._phase), right.top(),
                                right.left() + right.width() * (0.60 + 0.45 * self._phase), right.bottom())
        sheen.setColorAt(0.0, QColor(255, 255, 255, 0))
        sheen.setColorAt(0.5, QColor(255, 255, 255, 10))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillRect(right, sheen)

        # Text layout (right half)
        margin_x = right.left() + 46
        usable_w = right.width() - 92
        top_y = right.top() + 52

        title_font = QFont(self.font())
        title_font.setFamily(self.font().family() or "Exo 2")
        title_font.setPointSizeF(28.0)
        title_font.setWeight(QFont.Weight.DemiBold)
        p.setFont(title_font)
        title_grad = QLinearGradient(margin_x, top_y, margin_x + usable_w, top_y + 28)
        title_grad.setColorAt(0.0, QColor("#eff4ff"))
        title_grad.setColorAt(0.55, QColor("#d7dcff"))
        title_grad.setColorAt(1.0, QColor("#b9f6f4"))
        p.setPen(QPen(title_grad, 1))
        p.drawText(QRectF(margin_x, top_y, usable_w, 42), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "SPECTRA")

        sub_font = QFont(self.font())
        sub_font.setFamily(self.font().family() or "Exo 2")
        sub_font.setPointSizeF(10.8)
        sub_font.setWeight(QFont.Weight.Medium)
        p.setFont(sub_font)
        p.setPen(QColor("#b1b8c4"))
        p.drawText(
            QRectF(margin_x, top_y + 105, usable_w, 24),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._version_text,
        )

        status_font = QFont(self.font())
        status_font.setPointSizeF(9.2)
        status_font.setWeight(QFont.Weight.Normal)
        p.setFont(status_font)
        p.setPen(QColor("#8f97a3"))
        p.drawText(
            QRectF(margin_x, right.bottom() - 72, usable_w, 16),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._status_text,
        )

        # Loading bar (right half bottom)
        bar_rect = QRectF(margin_x, right.bottom() - 46, usable_w, 10)
        bar_path = QPainterPath()
        bar_path.addRoundedRect(bar_rect, 5, 5)
        p.fillPath(bar_path, QColor("#0f1218"))
        p.fillPath(bar_path, QColor(255, 255, 255, 6))

        # Base progress fill (smoothed)
        prog = self._progress
        if prog <= 0.01:
            # gentle "alive" base fill during early startup
            prog = 0.08 + 0.04 * (0.5 + 0.5 * math.sin(self._phase * math.tau))
        fill_w = max(0.0, min(bar_rect.width(), bar_rect.width() * prog))
        if fill_w > 0.0:
            fill_rect = QRectF(bar_rect.left(), bar_rect.top(), fill_w, bar_rect.height())
            fg = QLinearGradient(fill_rect.left(), fill_rect.top(), fill_rect.right(), fill_rect.bottom())
            fg.setColorAt(0.0, QColor("#6c57ff"))
            fg.setColorAt(0.42, QColor("#456bff"))
            fg.setColorAt(0.78, QColor("#3dbbff"))
            fg.setColorAt(1.0, QColor("#77ecff"))
            p.save()
            p.setClipPath(bar_path)
            p.fillRect(fill_rect, fg)
            p.restore()

        # Sweeping highlight
        sweep_w = max(28.0, bar_rect.width() * 0.16)
        sweep_x = bar_rect.left() - sweep_w + (bar_rect.width() + sweep_w * 1.8) * self._phase
        sweep_rect = QRectF(sweep_x, bar_rect.top() - 1, sweep_w, bar_rect.height() + 2)
        sweep = QLinearGradient(sweep_rect.left(), sweep_rect.top(), sweep_rect.right(), sweep_rect.top())
        sweep.setColorAt(0.0, QColor(255, 255, 255, 0))
        sweep.setColorAt(0.5, QColor(255, 255, 255, 44))
        sweep.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.save()
        p.setClipPath(bar_path)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
        p.fillRect(sweep_rect, sweep)
        p.restore()

        # outer card border / sheen
        border_grad = QLinearGradient(card.topLeft(), card.bottomRight())
        border_grad.setColorAt(0.0, QColor(255, 255, 255, 28))
        border_grad.setColorAt(0.45, QColor(255, 255, 255, 12))
        border_grad.setColorAt(1.0, QColor(255, 255, 255, 20))
        p.setClipping(False)
        p.setPen(QPen(border_grad, 1))
        p.drawRoundedRect(card, 20, 20)

        p.restore()

