"""Native line icons, the acoustic contour artwork and dashboard transitions."""

from math import cos, pi, sin

from PySide6.QtCore import QEasingCurve, QElapsedTimer, QPointF, QRectF, QSize, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsOpacityEffect, QLabel, QStackedWidget, QWidget

from .artwork import draw_cover
from .skins import skin_for


AMBIENT_PERIOD_MS = 8000


# Strokes use a 24-unit square so the same marks work on the rail and on cards.
STROKES = {
    "audio": [[(3,10),(3,14)],[(7,6),(7,18)],[(12,3),(12,21)],[(17,7),(17,17)],[(21,10),(21,14)]],
    "home": [[(3,4),(10,4),(10,11),(3,11),(3,4)],[(14,4),(21,4),(21,8),(14,8),(14,4)],[(3,15),(10,15),(10,20),(3,20),(3,15)],[(14,12),(21,12),(21,20),(14,20),(14,12)]],
    "catalog": [[(3,5),(9,4),(12,6),(15,4),(21,5),(21,19),(15,18),(12,20),(9,18),(3,19),(3,5)],[(12,6),(12,20)]],
    "box": [[(3,8),(12,3),(21,8),(12,13),(3,8),(3,17),(12,22),(21,17),(21,8)],[(12,13),(12,22)],[(7.5,5.5),(16.5,10.5)]],
    "history": [[(3,10),(4,7),(7,4),(12,3),(17,4),(20,7),(21,12),(20,16),(16,20),(12,21),(8,20),(5,18)],[(2,5),(3,10),(8,9)],[(12,7),(12,12),(16,14)]],
    "metrics": [[(4,3),(4,20),(21,20)],[(8,15),(8,12)],[(13,15),(13,8)],[(18,15),(18,5)]],
    "motion": [[(3,7),(10,7)],[(2,12),(8,12)],[(4,17),(10,17)],[(13,5),(21,12),(13,19),(13,5)]],
    "logout": [[(11,4),(4,4),(4,20),(11,20)],[(10,12),(21,12)],[(17,8),(21,12),(17,16)]],
    "arrow": [[(4,12),(20,12)],[(14,6),(20,12),(14,18)]],
    "file": [[(5,3),(14,3),(19,8),(19,21),(5,21),(5,3)],[(14,3),(14,8),(19,8)],[(8,14),(10,14),(11,11),(13,17),(15,14),(17,14)]],
    "play": [[(7,4),(20,12),(7,20),(7,4)]],
}


def icon(key, color, size=20, *, background=None):
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(2, 2)
    if background:
        p.setBrush(QColor(background))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(0, 0, size, size), size * .30, size * .30)
        inset = size * .19
        p.translate(inset, inset)
        scale = (size - 2 * inset) / 24
    else:
        scale = size / 24
    p.scale(scale, scale)
    p.setPen(QPen(QColor(color), 1.7, Qt.PenStyle.SolidLine,
                  Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    for points in STROKES[key]:
        path = QPainterPath(QPointF(*points[0]))
        for point in points[1:]:
            path.lineTo(QPointF(*point))
        p.drawPath(path)
    p.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def repaint_icon(widget):
    key, foreground, background, size = widget.skin_icon
    skin = skin_for(widget)
    symbol = icon(key, skin.colors[foreground], size, background=skin.colors[background] if background else None)
    if isinstance(widget, QLabel):
        widget.setPixmap(symbol.pixmap(QSize(size, size), 2.0))
    else:
        widget.setIcon(symbol)


def bind_icon(widget, key, foreground, size, background=None):
    widget.skin_icon = (key, foreground, background, size)
    repaint_icon(widget)


def icon_label(key, foreground, background, size):
    mark = QLabel()
    mark.setFixedSize(size, size)
    bind_icon(mark, key, foreground, size, background)
    return mark


class AmbientArt(QWidget):
    """Keep decorative motion on visible surfaces, with a stable quiet mode."""

    def __init__(self):
        super().__init__()
        self.phase = 0.
        self.motion_enabled = True
        self.clock = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.setInterval(32)
        self.timer.timeout.connect(self.advance)

    def advance(self):
        self.phase = (self.phase + self.clock.restart() * 2 * pi / AMBIENT_PERIOD_MS) % (2 * pi)
        self.update()

    def sync_timer(self):
        visible = self.isVisible() and not self.window().isMinimized()
        if self.motion_enabled and visible:
            if not self.timer.isActive():
                self.clock.start()
                self.timer.start()
        else:
            self.timer.stop()

    def showEvent(self, event):
        super().showEvent(event)
        self.sync_timer()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def set_motion(self, enabled):
        self.motion_enabled = enabled
        self.sync_timer()


class RailWave(AmbientArt):
    """Three decorative wave traces that stay visible between workbench pages."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(34)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        for band, role in enumerate(("railDim", "fft", "hot")):
            path = QPainterPath()
            for i in range(65):
                u = i / 64
                envelope = sin(pi * u) ** 1.6
                height = .32 * sin(2*pi*u - self.phase + band*.65)
                height += .11 * sin(5*pi*u + self.phase + band*.9)
                x, y = u*w, h * (.5 + envelope * height)
                if i:
                    path.lineTo(x, y)
                else:
                    path.moveTo(x, y)
            p.setPen(QPen(skin_for(self).color(role), 1.35))
            p.drawPath(path)


class ContourPanel(AmbientArt):
    def __init__(self, *, full=False):
        super().__init__()
        self.full = full

    def paintEvent(self, event):
        draw_cover(self, full=self.full)


class SkinTransition(QWidget):
    """Cross-fade the live page while a new skin is being applied."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.hide()
        self._snapshot = QPixmap()
        self._accent = QColor("#ffffff")
        self._progress = 0.0
        self.animation = QVariantAnimation(self)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.setDuration(460)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutSine)
        self.animation.valueChanged.connect(self._set_progress)
        self.animation.finished.connect(self.clear)

    def _set_progress(self, value):
        self._progress = float(value)
        self.update()

    def start(self, snapshot, accent):
        if snapshot is None or snapshot.isNull():
            return
        self.animation.stop()
        self._snapshot = snapshot
        self._accent = QColor(accent)
        self._progress = 0.0
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()
        self.animation.start()

    def clear(self):
        self.animation.stop()
        self._snapshot = QPixmap()
        self._progress = 0.0
        self.hide()

    def paintEvent(self, event):
        if self._snapshot.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(max(0.0, 1.0 - self._progress))
        painter.drawPixmap(self.rect(), self._snapshot)
        painter.setOpacity(1.0)

        x = self.width() * (-.2 + 1.4 * self._progress)
        width = self.width() * .16
        light = QLinearGradient(x - width, 0, x + width, self.height() * .12)
        tint = QColor(self._accent)
        for stop, alpha in ((0, 0), (.54, 16), (1, 0)):
            tint.setAlpha(round(alpha * sin(pi * self._progress)))
            light.setColorAt(stop, tint)
        painter.fillRect(self.rect(), light)
        painter.end()


class PageStack(QStackedWidget):
    """Fade the outgoing snapshot while the destination is already live."""
    def __init__(self):
        super().__init__()
        self.motion_enabled = True
        self.overlay = QLabel(self)
        self.overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.overlay.hide()
        self.opacity = QGraphicsOpacityEffect(self.overlay)
        self.overlay.setGraphicsEffect(self.opacity)
        self.transition = QVariantAnimation(self)
        self.transition.setStartValue(1.)
        self.transition.setEndValue(0.)
        self.transition.setDuration(190)
        self.transition.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.transition.valueChanged.connect(self.opacity.setOpacity)
        self.transition.finished.connect(self.clear_transition)

    def clear_transition(self):
        self.transition.stop()
        self.overlay.hide()
        self.overlay.clear()

    def go(self, index):
        if self.currentIndex() == index:
            return
        self.clear_transition()
        snapshot = self.currentWidget().grab() if self.motion_enabled and self.isVisible() else None
        self.setCurrentIndex(index)
        if snapshot is not None:
            self.overlay.setGeometry(self.currentWidget().geometry())
            self.overlay.setPixmap(snapshot)
            self.opacity.setOpacity(1.)
            self.overlay.raise_()
            self.overlay.show()
            self.transition.start()

    def hideEvent(self, event):
        self.clear_transition()
        super().hideEvent(event)

    def resizeEvent(self, event):
        self.clear_transition()
        super().resizeEvent(event)
