"""Time-frequency view of the original recording with a fixed dBFS color scale."""

from functools import lru_cache

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QWidget


from .skins import skin_for

BANDS = (0, .22, .43, .64, .82, 1)


def spectrogram_db(samples, max_columns=768):
    """512-sample Hann windows with 128-sample hops, max-pooled for display."""
    samples = np.asarray(samples, dtype=np.float32)
    size, hop = 512, 128
    if samples.size == 0:
        return np.empty((0, size // 2 + 1), dtype=np.float32)
    padded = np.pad(samples, (size // 2, size // 2 - 1))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    columns = min(max_columns, len(frames))
    peaks = np.zeros((columns, size // 2 + 1), dtype=np.float32)
    window = np.hanning(size)
    for first in range(0, len(frames), 256):
        part = frames[first:first + 256]
        amplitudes = np.abs(np.fft.rfft(part * window, axis=1)) * (2 / window.sum())
        amplitudes[:, (0, -1)] *= .5
        buckets = np.arange(first, first + len(part)) * columns // len(frames)
        starts = np.r_[0, np.flatnonzero(np.diff(buckets)) + 1]
        keys = buckets[starts]
        peaks[keys] = np.maximum(peaks[keys], np.maximum.reduceat(amplitudes, starts, axis=0))
    return 20 * np.log10(np.maximum(peaks, 1e-6))


@lru_cache(maxsize=3)
def color_table(heat):
    colors = np.array([QColor(color).getRgb()[:3] for color in heat])
    rgb = np.stack([np.interp(np.linspace(0, 1, 256), BANDS, channel) for channel in colors.T], axis=1)
    return [QColor(*map(int, color)).rgb() for color in rgb]


def make_image(levels, heat):
    pixels = np.ascontiguousarray(np.rint(np.clip((levels.T[::-1] + 80) / 80, 0, 1) * 255), dtype=np.uint8)
    height, width = pixels.shape
    img = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_Indexed8).copy()
    img.setColorTable(color_table(heat))
    return img


class Spectrogram(QWidget):
    seek_requested = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumHeight(138)
        self.setAccessibleName("录音时频图")
        self.clear()

    def clear(self):
        self.levels = None
        self.image = QImage()
        self.duration = 0.
        self.top_hz = 0.
        self.play_seconds = None
        self.hover = None
        self.update()

    def set_data(self, levels, duration, sample_rate):
        self.clear()
        if levels.size and duration > 0:
            self.levels = levels
            self.image_skin = skin_for(self).key
            self.image = make_image(levels, skin_for(self).heat)
            self.duration = duration
            self.top_hz = sample_rate / 2
            self.update()

    def plot_rect(self):
        return QRectF(self.rect()).adjusted(41, 18, -10, -22)

    def set_play_seconds(self, seconds):
        if seconds != self.play_seconds:
            self.play_seconds = seconds
            self.update()

    def coordinates(self, point):
        rect = self.plot_rect()
        if self.levels is None or not rect.contains(point) or rect.isEmpty():
            return None
        return ((point.x() - rect.left()) / rect.width(), (rect.bottom() - point.y()) / rect.height())

    def mouseMoveEvent(self, event):
        self.hover = self.coordinates(event.position())
        self.update()

    def mousePressEvent(self, event):
        uv = self.coordinates(event.position())
        if uv is not None and event.button() == Qt.MouseButton.LeftButton:
            self.seek_requested.emit(uv[0] * self.duration)
            event.accept()
            return
        super().mousePressEvent(event)

    def leaveEvent(self, event):
        self.hover = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        skin = skin_for(self)
        p = QPainter(self)
        rect = self.plot_rect()
        font = QFont(self.font())
        font.setPixelSize(11)
        p.setFont(font)
        p.setPen(skin.color("axis"))
        if self.levels is None:
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "选择课程音频以查看时频图")
            return
        if self.image_skin != skin.key:
            self.image.setColorTable(color_table(skin.heat))
            self.image_skin = skin.key
        p.drawImage(rect, self.image)
        for fraction in (0, .5, 1):
            y = rect.bottom() - fraction * rect.height()
            p.drawText(QRectF(0, y-8, 35, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{fraction*self.top_hz/1000:g} kHz")
        p.drawText(QPointF(rect.left(), rect.bottom()+15), "0 s")
        p.drawText(QRectF(rect.left(), rect.bottom()+2, rect.width(), 18), Qt.AlignmentFlag.AlignRight,
                   f"{self.duration:.2f} s")
        w = min(68., rect.width()/4)
        grad = QLinearGradient(rect.left()+61, 0, rect.left()+61+w, 0)
        for stop, shade in zip(BANDS, skin.heat):
            grad.setColorAt(stop, QColor(shade))
        p.drawText(QPointF(rect.left(), 12), "≤−80 dBFS")
        p.fillRect(QRectF(rect.left()+61, 7, w, 4), grad)
        p.drawText(QPointF(rect.left()+66+w, 12), "0")
        if self.play_seconds is not None:
            x = rect.left() + rect.width()*min(max(0, self.play_seconds/self.duration), 1)
            p.setPen(QPen(skin.color("cursor"), 2))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        if self.hover is not None:
            u, v = self.hover
            x, y = rect.left()+u*rect.width(), rect.bottom()-v*rect.height()
            p.setPen(QPen(skin.color("axis"), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            nt, nf = self.levels.shape
            col, row = min(int(u*nt), nt-1), round(v*(nf-1))
            value = self.levels[col, row]
            text = f"{u*self.duration:.2f} s    {row*self.top_hz/(nf-1):.0f} Hz    {value:.1f} dBFS"
            width = p.fontMetrics().horizontalAdvance(text) + 12
            tip = QRectF(min(max(0, x+6), self.width()-width), rect.top(), width, 18)
            p.fillRect(tip, skin.color("axis"))
            p.setPen(skin.color("plot"))
            p.drawText(tip, Qt.AlignmentFlag.AlignCenter, text)
