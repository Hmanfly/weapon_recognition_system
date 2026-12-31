"""Reusable controls and interactive audio plots for the desktop workbench."""

from collections.abc import Iterable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QFrame, QLabel, QPushButton, QScrollArea,
    QTableWidget, QVBoxLayout, QWidget,
)


from .skins import skin_for


MODEL_NAMES = {
    "knn": "KNN", "svm": "SVM", "cnn": "CNN", "beats": "BEATs · 冻结",
    "beats_optimized": "BEATs · 优化版",
    "beats_partial": "BEATs · 部分微调", "beats_full": "BEATs · 全参数微调",
}


class ComboBox(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(skin_for(self).color("railDim" if self.objectName() == "railSkin" else "muted"), 1.5))
        x, y = self.width() - 14, self.height() / 2
        chevron = QPainterPath(QPointF(x - 4, y - 2))
        chevron.lineTo(x, y + 2)
        chevron.lineTo(x + 4, y - 2)
        painter.drawPath(chevron)


def label(text: str, style: str = "", wrap: bool = False) -> QLabel:
    view = QLabel(text)
    view.setTextFormat(Qt.TextFormat.PlainText)
    view.setObjectName(style)
    view.setWordWrap(wrap)
    return view


def button(text: str, *, primary: bool = False) -> QPushButton:
    view = QPushButton(text)
    view.setCursor(Qt.CursorShape.PointingHandCursor)
    if primary:
        view.setObjectName("primary")
    return view


def card(style="card") -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName(style)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 13, 16, 13)
    layout.setSpacing(8)
    return frame, layout


def page() -> tuple[QWidget, QVBoxLayout]:
    content = QWidget()
    content.setObjectName("canvas")
    layout = QVBoxLayout(content)
    layout.setContentsMargins(28, 22, 28, 22)
    layout.setSpacing(13)
    return content, layout


def scrolling(content: QWidget) -> QScrollArea:
    view = QScrollArea()
    view.setWidgetResizable(True)
    view.setWidget(content)
    return view


def format_number(value) -> str:
    return f"{value:g}" if value is not None else "未提供"


def select_row(view: QTableWidget, length: int) -> int | None:
    rows = view.selectionModel().selectedRows()
    if rows and 0 <= rows[0].row() < length:
        return rows[0].row()
    return None


class AudioChart(QWidget):
    seek_requested = Signal(float)

    def __init__(self, x_unit: str, *, bipolar: bool = False):
        super().__init__()
        self.x_unit = x_unit
        self.bipolar = bipolar
        self.values = None
        self._layer = None
        self.hover_index = None
        self.play_seconds = None
        self.setMouseTracking(True)
        self.setMinimumHeight(138)
        self.setAccessibleName("时域波形" if bipolar else "FFT 幅度频谱")

    def clear(self):
        self._layer = None
        self.hover_index = None
        self.play_seconds = None
        self.values = None
        self.update()

    def set_values(self, x, y):
        x = np.asarray(x)
        y = np.asarray(y)
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        self._layer = None
        self.hover_index = None
        self.values = (x, y) if len(x) > 1 else None
        self.update()

    def plot_rect(self):
        return QRectF(self.rect()).adjusted(40, 14, -9, -23)

    def set_play_seconds(self, value):
        if self.play_seconds != value:
            self.play_seconds = value
            self.update()

    def resizeEvent(self, event):
        self._layer = None
        super().resizeEvent(event)

    def mouseMoveEvent(self, event):
        bounds = self.plot_rect()
        self.hover_index = None
        if self.values is not None and bounds.contains(event.position()):
            x, _ = self.values
            value = (event.position().x() - bounds.left()) / bounds.width() * x[-1]
            idx = min(int(np.searchsorted(x, value)), len(x) - 1)
            if idx and value - x[idx - 1] < x[idx] - value:
                idx -= 1
            self.hover_index = idx
        self.update()

    def mousePressEvent(self, event):
        bounds = self.plot_rect()
        if (event.button() == Qt.MouseButton.LeftButton and self.bipolar and self.values is not None
                and bounds.contains(event.position()) and bounds.width() > 0):
            fraction = (event.position().x() - bounds.left()) / bounds.width()
            self.seek_requested.emit(float(self.values[0][-1]) * fraction)
            event.accept()
            return
        super().mousePressEvent(event)

    def leaveEvent(self, event):
        self.hover_index = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        bounds = self.plot_rect()
        dpr = self.devicePixelRatioF()
        skin = skin_for(self)
        if self._layer is None or self._layer.devicePixelRatio() != dpr or self._layer_skin != skin.key:
            self._layer_skin = skin.key
            self._layer = QPixmap(self.size() * dpr)
            self._layer.setDevicePixelRatio(dpr)
            self._layer.fill(Qt.GlobalColor.transparent)
            layer = QPainter(self._layer)
            layer.setRenderHint(QPainter.RenderHint.Antialiasing)
            font = QFont(self.font())
            font.setPixelSize(11)
            layer.setFont(font)
            self.draw_plot(layer, bounds)
            layer.end()
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._layer)
        if self.values is None:
            return
        x, y = self.values
        end = float(x[-1]) or 1.
        def cursor(value, color):
            fraction = min(max(value / end, 0.), 1.)
            pos = bounds.left() + fraction * bounds.width()
            painter.setPen(QPen(QColor(color), 1.5))
            painter.drawLine(QPointF(pos, bounds.top()), QPointF(pos, bounds.bottom()))
            return pos
        if self.play_seconds is not None and self.bipolar:
            cursor(self.play_seconds, skin.colors["cursor"])
        if self.hover_index is not None:
            idx = self.hover_index
            pos = cursor(x[idx], skin.colors["axis"])
            text = (f"{x[idx]:.3f} s   {y[idx]:+.3f}" if self.bipolar
                    else f"{x[idx]:.0f} Hz   {y[idx]:.1f} dB")
            width = painter.fontMetrics().horizontalAdvance(text) + 14
            tip = QRectF(min(max(0, pos + 6), self.width() - width), 0, width, 22)
            painter.fillRect(tip, skin.color("axis"))
            painter.setPen(skin.color("plot"))
            painter.drawText(tip, Qt.AlignmentFlag.AlignCenter, text)

    def draw_plot(self, painter, bounds):
        skin = skin_for(self)
        painter.setPen(QPen(skin.color("grid"), 1))
        if self.values is None:
            for fraction in (0, 0.25, 0.5, 0.75, 1):
                painter.drawLine(QPointF(bounds.left(), bounds.top() + fraction * bounds.height()),
                                 QPointF(bounds.right(), bounds.top() + fraction * bounds.height()))
            painter.setPen(skin.color("axis"))
            painter.drawText(bounds, Qt.AlignmentFlag.AlignCenter, "选择课程音频以查看图形")
            return

        x, y = self.values
        x_end = float(x[-1]) or 1.0
        y_max = max(float(np.max(y)), 0.01) if self.bipolar else max(float(np.max(y)), 0.0)
        y_min = -max(abs(float(np.min(y))), y_max) if self.bipolar else min(float(np.min(y)), -1.0)
        if self.bipolar:
            y_max = -y_min
        else:
            y_min = max(y_min, y_max - 100.0)
        angle = y_max - y_min
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            offset = bounds.top() + fraction * bounds.height()
            painter.setPen(QPen(skin.color("grid"), 1))
            painter.drawLine(QPointF(bounds.left(), offset), QPointF(bounds.right(), offset))
            painter.setPen(skin.color("axis"))
            ticks = y_max - fraction * angle
            painter.drawText(QRectF(0, offset - 9, 37, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             f"{ticks:.2f}" if self.bipolar else f"{ticks:.0f}")
        painter.setPen(skin.color("axis"))
        painter.drawText(QRectF(bounds.left(), bounds.bottom() + 4, bounds.width(), 19),
                         Qt.AlignmentFlag.AlignLeft, "0")
        painter.drawText(QRectF(bounds.left(), bounds.bottom() + 4, bounds.width(), 19),
                         Qt.AlignmentFlag.AlignRight, f"{x_end:.2f} {self.x_unit}" if self.bipolar else f"{x_end:.0f} {self.x_unit}")
        limit = max(int(bounds.width()) * 3, 100)
        if len(x) > limit:
            # Preserve transient peaks when downsampling the points for screen drawing.
            edges = np.linspace(0, len(x), max(limit // 2, 2) + 1, dtype=int)
            indices = []
            for start, stop in zip(edges[:-1], edges[1:]):
                chunk = y[start:stop]
                indices.extend(sorted((start + int(np.argmin(chunk)), start + int(np.argmax(chunk)))))
            x, y = x[indices], y[indices]
        path = QPainterPath()
        for index, (time, amplitude) in enumerate(zip(x, y)):
            px = bounds.left() + float(time) / x_end * bounds.width()
            py = bounds.bottom() - max(float(amplitude) - y_min, 0) / angle * bounds.height()
            if index == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        painter.setClipRect(bounds)
        if not self.bipolar:
            fill = QPainterPath(path)
            fill.lineTo(bounds.bottomRight())
            fill.lineTo(bounds.bottomLeft())
            fill.closeSubpath()
            gradient = QLinearGradient(0, bounds.top(), 0, bounds.bottom())
            gradient.setColorAt(0, skin.color("fft", 110))
            gradient.setColorAt(1, skin.color("fft", 8))
            painter.fillPath(fill, gradient)
        painter.setPen(QPen(skin.color("wave" if self.bipolar else "fft"), 1.25))
        painter.drawPath(path)


class BarChart(QWidget):
    def __init__(self, scale_max: float | None = None):
        super().__init__()
        self.values = []
        self.scale_max = scale_max
        self.setMinimumHeight(122)
        self.setAccessibleName("分类结果柱状图")

    def set_values(self, values: Iterable[tuple[str, float, str]]):
        self.values = list(values)[:7]
        self.setMinimumHeight(max(122, len(self.values) * 28 + 4))
        self.update()

    def paintEvent(self, _):
        skin = skin_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.values:
            painter.setPen(skin.color("muted"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "暂无统计记录")
            return

        largest = self.scale_max or max((value for _, value, _ in self.values), default=1) or 1
        font_metrics = painter.fontMetrics()
        longest_label = max(font_metrics.horizontalAdvance(title) for title, _, _ in self.values)
        label_width = max(111, min(longest_label + 4, self.width() // 3))
        bar_left = label_width + 7
        width = max(self.width() - bar_left - 64, 1)
        for row, (title, value, annotation) in enumerate(self.values):
            y = 4 + row * 28
            painter.setPen(skin.color("ink"))
            short_title = font_metrics.elidedText(title, Qt.TextElideMode.ElideRight, label_width)
            painter.drawText(QRectF(0, y, label_width, 23), Qt.AlignmentFlag.AlignVCenter, short_title)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(skin.color("head"))
            painter.drawRoundedRect(QRectF(bar_left, y + 5, width, 12), 5, 5)
            gradient = QLinearGradient(bar_left, 0, bar_left + width, 0)
            gradient.setColorAt(0, skin.color("focus"))
            gradient.setColorAt(1, skin.color("primary"))
            painter.setBrush(gradient)
            painter.drawRoundedRect(QRectF(bar_left, y + 5, width * max(value, 0) / largest, 12), 5, 5)
            painter.setPen(skin.color("ink"))
            painter.drawText(QRectF(self.width() - 59, y, 59, 23),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, annotation)
