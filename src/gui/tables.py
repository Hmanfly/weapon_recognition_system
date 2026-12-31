"""Consistent header, data and number alignment for every workbench table."""

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QStyle, QStyledItemDelegate, QTableWidget, QTableWidgetItem,
)

from .skins import skin_for

PAD = 10
ALIGN = Qt.AlignmentFlag


def draw_cell_text(painter, rect, alignment, text):
    inner = rect.adjusted(PAD, 0, -PAD, 0)
    short = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max(0, inner.width()))
    painter.drawText(inner, alignment, short)


class TableHeader(QHeaderView):
    def paintSection(self, painter, rect, column):
        painter.save()
        skin = skin_for(self)
        painter.fillRect(rect, skin.color("head"))
        painter.setPen(skin.color("rule"))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        font = QFont(self.font())
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(skin.color("muted"))
        item = self.parentWidget().horizontalHeaderItem(column)
        if item:
            draw_cell_text(painter, rect, item.textAlignment(), item.text())
        painter.restore()


class TableCells(QStyledItemDelegate):
    def paint(self, painter, option, index):
        painter.save()
        skin = skin_for(self.parent())
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.fillRect(option.rect, skin.color("selected" if selected else "surface" if index.row() % 2 == 0 else "alt"))
        painter.setPen(skin.color("rule", 140))
        painter.drawLine(option.rect.bottomLeft(), option.rect.bottomRight())
        if selected and index.column() == 0:
            painter.fillRect(option.rect.left(), option.rect.top(), 3, option.rect.height(), skin.color("primary"))
        value = index.data() or ""
        if index.column() == 0:
            font = QFont(option.font)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
        painter.setPen(skin.color("muted" if value in ("未提供", "—") else "ink"))
        draw_cell_text(painter, option.rect, index.data(Qt.ItemDataRole.TextAlignmentRole), value)
        painter.restore()


class DataTable(QTableWidget):
    def __init__(self, headers, widths, numeric, empty):
        super().__init__(0, len(headers))
        self.ideal_widths = widths or (100,) * len(headers)
        self.empty_text = empty
        self._sizing = False
        self.setHorizontalHeader(TableHeader(Qt.Orientation.Horizontal, self))
        self.setHorizontalHeaderLabels(headers)
        self.setItemDelegate(TableCells(self))
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(35)
        head = self.horizontalHeader()
        head.setMinimumSectionSize(40)
        head.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        head.setFixedHeight(35)
        head.setHighlightSections(False)
        for column in range(len(headers)):
            alignment = ALIGN.AlignRight if column in numeric else ALIGN.AlignLeft
            self.horizontalHeaderItem(column).setTextAlignment(alignment | ALIGN.AlignVCenter)
        # The viewport width changes when the vertical scrollbar appears, even
        # if the window itself keeps exactly the same size.
        self.viewport().installEventFilter(self)

    def eventFilter(self, watched, event):
        if watched is self.viewport() and event.type() == QEvent.Type.Resize and not self._sizing:
            self.fit_columns(event.size().width())
        return super().eventFilter(watched, event)

    def fit_columns(self, width):
        metrics = self.horizontalHeader().fontMetrics()
        minima = [max(48, metrics.horizontalAdvance(self.horizontalHeaderItem(i).text()) + 2 * PAD + 5)
                  for i in range(self.columnCount())]
        minimum = sum(minima)
        extra = max(0, width - minimum)
        weights = [max(8, ideal - base) for ideal, base in zip(self.ideal_widths, minima)]
        total = sum(weights)
        consumed = 0
        self._sizing = True
        try:
            for i, (base, weight) in enumerate(zip(minima, weights)):
                following = consumed + weight
                self.setColumnWidth(i, base + round(extra * following / total) - round(extra * consumed / total))
                consumed = following
        finally:
            self._sizing = False

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.rowCount():
            painter = QPainter(self.viewport())
            painter.setPen(skin_for(self).color("muted"))
            painter.drawText(self.viewport().rect().adjusted(10, 3, -10, -3), ALIGN.AlignCenter, self.empty_text)


def table(headers, widths=(), *, numeric=(), empty="暂无符合条件的记录"):
    return DataTable(headers, widths, numeric, empty)


def fill_table(view, rows):
    rows = list(rows)
    view.setUpdatesEnabled(False)
    try:
        view.clearContents()
        view.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                text = str(value) if value is not None else "—"
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                item.setTextAlignment(ALIGN(view.horizontalHeaderItem(column).textAlignment()))
                view.setItem(row, column, item)
    finally:
        view.setUpdatesEnabled(True)
