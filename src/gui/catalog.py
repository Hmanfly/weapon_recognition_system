"""Weapon catalog and inventory screens."""

from collections import Counter
from dataclasses import replace

from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLineEdit,
    QMessageBox, QVBoxLayout, QWidget,
)

from src.management.weapon import Weapon

from .tables import fill_table, table
from .widgets import ComboBox, button, format_number, label, page, select_row


def category_options(combo, categories):
    current = combo.currentData()
    combo.blockSignals(True)
    combo.clear()
    combo.addItem("全部类别", None)
    for category in sorted(set(categories), key=str.casefold):
        combo.addItem(category or "未提供类别", category)
    index = combo.findData(current)
    combo.setCurrentIndex(max(index, 0))
    combo.blockSignals(False)


class WeaponForm(QDialog):
    FIELDS = (
        ("name", "武器名称"), ("category", "游戏类别"), ("damage", "伤害"),
        ("fire_rate", "射速（发/分钟）"), ("firing_mode", "开火模式"),
        ("magazine_capacity", "弹匣容量"), ("default_magazines", "默认备用弹匣"),
        ("default_loaded", "默认枪内弹量"), ("audio_label", "课程音频标签"),
    )

    def __init__(self, service, weapon: Weapon | None, parent):
        super().__init__(parent)
        self.setWindowTitle("编辑武器" if weapon else "新增武器")
        self.setMinimumWidth(420)
        self.weapon = weapon or Weapon("", category="PUBG")
        self.service = service
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 18, 18, 18)
        form = QFormLayout()
        self.fields = {}
        for name, title in self.FIELDS:
            raw_value = getattr(self.weapon, name)
            edit = QLineEdit("" if raw_value is None else str(raw_value))
            edit.setObjectName(name)
            edit.setAccessibleName(title)
            form.addRow(title, edit)
            self.fields[name] = edit
        self.fields["audio_label"].setPlaceholderText("例如 m4，可留空")
        outer.addLayout(form)
        self.status = label("", "error", True)
        outer.addWidget(self.status)
        controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        controls.button(QDialogButtonBox.StandardButton.Save).setText("保存")
        controls.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        controls.accepted.connect(self.save)
        controls.rejected.connect(self.reject)
        outer.addWidget(controls)

    def save(self):
        values = {name: edit.text().strip() for name, edit in self.fields.items()}
        numeric = {
            "damage": float, "fire_rate": float, "magazine_capacity": int,
            "default_magazines": int, "default_loaded": int,
        }
        for name, cast in numeric.items():
            raw_value = values[name]
            try:
                values[name] = cast(raw_value) if raw_value else (0 if name.startswith("default_") else None)
            except ValueError:
                title = dict(self.FIELDS)[name]
                self.status.setText(f"{title}应填写有效数字。")
                return
        try:
            self.service.save(replace(self.weapon, **values))
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.accept()


class CatalogPage(QWidget):
    def __init__(self, service, changed):
        super().__init__()
        self.service = service
        self.changed = changed
        content, layout = page()
        header = QHBoxLayout()
        header.addWidget(label("武器资料", "title"))
        header.addStretch(1)
        create = button("新增武器", primary=True)
        create.clicked.connect(self.create)
        header.addWidget(create)
        layout.addLayout(header)
        layout.addWidget(label("射速以发/分钟计，伤害沿用课程原表。", "muted"))

        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("按武器名称搜索")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.refresh)
        self.categories = ComboBox()
        self.categories.setAccessibleName("游戏类别")
        self.categories.currentIndexChanged.connect(self.refresh)
        self.sort = ComboBox()
        self.sort.setAccessibleName("排序项目")
        for title, key in (("名称", "name"), ("伤害", "damage"), ("射速", "fire_rate")):
            self.sort.addItem(title, key)
        self.sort.currentIndexChanged.connect(self.refresh)
        self.direction = ComboBox()
        self.direction.setAccessibleName("排序类型")
        self.direction.addItem("升序", "asc")
        self.direction.addItem("降序", "desc")
        self.direction.currentIndexChanged.connect(self.refresh)
        filters.addWidget(self.search, 1)
        filters.addWidget(self.categories)
        for combo in (self.sort, self.direction):
            combo.setStyleSheet("QComboBox { min-width: 42px; }")
            combo.setFixedWidth(102)
            filters.addSpacing(8)
            filters.addWidget(label(combo.accessibleName(), "muted"))
            filters.addWidget(combo)
        layout.addLayout(filters)

        self.rows = []
        self.table = table(("名称", "游戏类别", "伤害", "射速", "开火模式", "弹匣容量", "音频标签"),
                           (135, 115, 75, 84, 150, 96, 105), numeric=(2, 3, 5))
        self.table.cellDoubleClicked.connect(self.edit)
        self.table.itemSelectionChanged.connect(self.sync)
        layout.addWidget(self.table, 1)
        controls = QHBoxLayout()
        self.status = label("", "muted", True)
        controls.addWidget(self.status, 1)
        self.edit_button = button("编辑所选")
        self.edit_button.clicked.connect(self.edit)
        self.delete_button = button("删除所选")
        self.delete_button.clicked.connect(self.delete)
        controls.addWidget(self.edit_button)
        controls.addWidget(self.delete_button)
        layout.addLayout(controls)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(content)
        self.refresh()

    def refresh(self, *_):
        all_weapons = self.service.list()
        category_options(self.categories, (record.category for record in all_weapons))
        self.rows = self.service.list(
            self.search.text(), self.categories.currentData(), self.sort.currentData(), self.direction.currentData()
        )
        fill_table(self.table, (
            (
                row.name, row.category or "未提供", format_number(row.damage), format_number(row.fire_rate),
                row.firing_mode or "未提供", format_number(row.magazine_capacity), row.audio_label or "—",
            )
            for row in self.rows
        ))
        self.status.setText(f"显示 {len(self.rows)} 项 · 武器库共 {len(all_weapons)} 项")
        self.sync()

    def sync(self):
        selected = select_row(self.table, len(self.rows)) is not None
        self.edit_button.setEnabled(selected)
        self.delete_button.setEnabled(selected)

    def create(self):
        if WeaponForm(self.service, None, self).exec() == QDialog.DialogCode.Accepted:
            self.changed()

    def edit(self, *_):
        index = select_row(self.table, len(self.rows))
        if index is not None and WeaponForm(self.service, self.rows[index], self).exec() == QDialog.DialogCode.Accepted:
            self.changed()

    def delete(self):
        index = select_row(self.table, len(self.rows))
        if index is None:
            return
        weapon = self.rows[index]
        response = QMessageBox.question(
            self, "删除武器", f"删除 {weapon.name} 将同时移除各玩家库存中的对应条目。确认删除？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if response == QMessageBox.StandardButton.Yes:
            self.service.delete(weapon.id)
            self.changed()


class InventoryPage(QWidget):
    def __init__(self, weapons, inventory, changed):
        super().__init__()
        self.weapons = weapons
        self.inventory = inventory
        self.changed = changed
        self.player = None
        self.rows = []
        content, layout = page()
        header = QHBoxLayout()
        header.addWidget(label("我的库存", "title"))
        header.addStretch(1)
        self.add_weapon = ComboBox()
        self.add_weapon.setAccessibleName("库存待添加武器")
        self.add_weapon.currentIndexChanged.connect(self.sync)
        self.add_button = button("加入库存", primary=True)
        self.add_button.clicked.connect(self.add)
        header.addWidget(self.add_weapon)
        header.addWidget(self.add_button)
        layout.addLayout(header)
        self.description = label("", "muted", True)
        layout.addWidget(self.description)

        filters = QHBoxLayout()
        self.categories = ComboBox()
        self.categories.setAccessibleName("库存类别筛选")
        self.categories.currentIndexChanged.connect(self.refresh)
        filters.addWidget(self.categories)
        self.counts = label("", "muted", True)
        filters.addWidget(self.counts, 1)
        layout.addLayout(filters)
        self.table = table(("武器", "游戏类别", "弹匣容量", "备用弹匣", "枪内弹量", "剩余总弹量"), (160, 140, 100, 100, 100, 100),
                           numeric=(2, 3, 4, 5), empty="从上方选择武器，加入你的第一项库存")
        self.table.itemSelectionChanged.connect(self.sync)
        layout.addWidget(self.table, 1)

        actions = QHBoxLayout()
        self.magazines = QLineEdit()
        self.magazines.setPlaceholderText("备用弹匣数")
        self.magazines.setAccessibleName("备用弹匣数")
        self.loaded = QLineEdit()
        self.loaded.setPlaceholderText("枪内弹量")
        self.loaded.setAccessibleName("枪内弹量")
        self.save_button = button("保存弹量")
        self.save_button.clicked.connect(self.save_ammo)
        self.remove_button = button("移出库存")
        self.remove_button.clicked.connect(self.remove)
        actions.addWidget(self.magazines)
        actions.addWidget(self.loaded)
        actions.addWidget(self.save_button)
        actions.addStretch(1)
        actions.addWidget(self.remove_button)
        layout.addLayout(actions)
        self.status = label("", "status", True)
        layout.addWidget(self.status)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(content)
        self.sync()

    def set_player(self, player):
        self.player = player
        self.status.setText("")
        self.refresh()

    def refresh(self, *_):
        items = self.inventory.list(self.player) if self.player else []
        options = {item.weapon.id for item in items}
        old = self.add_weapon.currentData()
        self.add_weapon.blockSignals(True)
        self.add_weapon.clear()
        self.add_weapon.addItem("选择武器", None)
        for weapon in self.weapons.list():
            if weapon.id not in options:
                self.add_weapon.addItem(weapon.name, weapon.id)
        self.add_weapon.setCurrentIndex(max(0, self.add_weapon.findData(old)))
        self.add_weapon.blockSignals(False)
        category_options(self.categories, (item.weapon.category for item in items))
        category = self.categories.currentData()
        self.rows = [item for item in items if category is None or item.weapon.category == category]
        fill_table(self.table, (
            (
                item.weapon.name, item.weapon.category or "未提供", format_number(item.weapon.magazine_capacity),
                item.magazines, item.loaded, item.remaining,
            ) for item in self.rows
        ))
        counts = Counter(item.weapon.category or "未提供类别" for item in items)
        categories = "  ·  ".join(f"{name} {count}" for name, count in sorted(counts.items()))
        self.counts.setText(f"当前筛选 {len(self.rows)} 项" + (f"  /  {categories}" if categories else ""))
        self.description.setText(
            f"{self.player.username} · 持有 {len(items)} 项武器 · 剩余弹量 {sum(item.remaining for item in items)}"
            if self.player else ""
        )
        self.sync()

    def sync(self, *_):
        index = select_row(self.table, len(self.rows))
        if index is not None:
            item = self.rows[index]
            self.magazines.setText(str(item.magazines))
            self.loaded.setText(str(item.loaded))
        else:
            self.magazines.clear()
            self.loaded.clear()
        for widget in (self.magazines, self.loaded, self.save_button, self.remove_button):
            widget.setEnabled(index is not None)
        self.add_button.setEnabled(bool(self.player and self.add_weapon.currentData()))

    def display(self, message, error=False):
        self.status.setObjectName("error" if error else "status")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.status.setText(message)

    def add(self):
        if self.player is None or not self.add_weapon.currentData():
            return
        try:
            self.inventory.add(self.player, self.add_weapon.currentData())
        except ValueError as exc:
            self.display(str(exc), True)
            return
        self.changed()
        self.display("已加入库存。")

    def save_ammo(self):
        index = select_row(self.table, len(self.rows))
        if self.player is None or index is None:
            return
        try:
            magazines, loaded = int(self.magazines.text()), int(self.loaded.text())
        except ValueError:
            self.display("请将备用弹匣和枪内弹量填写为整数。", True)
            return
        try:
            self.inventory.set_ammo(self.player, self.rows[index].weapon.id, magazines, loaded)
        except ValueError as exc:
            self.display(str(exc), True)
            return
        self.changed()
        self.display("弹量已保存。")

    def remove(self):
        index = select_row(self.table, len(self.rows))
        if self.player is not None and index is not None:
            self.inventory.remove(self.player, self.rows[index].weapon.id)
            self.changed()
            self.display("已移出库存。")
