"""Searchable keyboard navigation for a signed-in workbench session."""

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QDialog, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout

from .widgets import label


class CommandPalette(QDialog):
    def __init__(self, commands, parent):
        super().__init__(parent)
        self.setWindowTitle("快捷指令")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setFixedWidth(460)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索页面或操作…")
        self.search.setAccessibleName("搜索指令")
        layout.addWidget(self.search)
        self.list = QListWidget()
        self.list.setAccessibleName("匹配的指令")
        self.list.setFixedHeight(216)
        self.list.setObjectName("commands")
        layout.addWidget(self.list)
        self.hint = label("", "muted")
        layout.addWidget(self.hint)
        self.commands = commands
        self.chosen = None
        self.search.textChanged.connect(self.filter)
        self.search.returnPressed.connect(self.run_current)
        self.list.itemActivated.connect(self.run_current)
        self.list.itemClicked.connect(self.run_current)
        self.search.installEventFilter(self)
        self.filter("")
        self.search.setFocus()

    def filter(self, text):
        self.list.clear()
        tokens = text.casefold().split()
        for i, (name, keywords, _) in enumerate(self.commands):
            if all(token in f"{name} {keywords}".casefold() for token in tokens):
                item = QListWidgetItem(name)
                item.setData(Qt.ItemDataRole.UserRole, i)
                self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)
        self.hint.setText("↑ ↓ 选择　 Enter 打开　 Esc 关闭" if self.list.count() else "没有匹配的指令，请更换关键词。")

    def eventFilter(self, watched, event):
        if watched is self.search and event.type() == QEvent.Type.KeyPress and self.list.count():
            if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                step = 1 if event.key() == Qt.Key.Key_Down else -1
                self.list.setCurrentRow((self.list.currentRow() + step) % self.list.count())
                return True
        return super().eventFilter(watched, event)

    def run_current(self, *_):
        item = self.list.currentItem()
        if item is not None:
            self.chosen = self.commands[item.data(Qt.ItemDataRole.UserRole)][2]
            self.accept()
