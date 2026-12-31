"""Per-player history and views of saved experiment results."""

from collections import Counter
import csv
from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QSizePolicy, QVBoxLayout, QWidget

from .tables import fill_table, table
from .widgets import MODEL_NAMES, ComboBox, BarChart, button, card, label, page, scrolling


VARIANTS = {
    "validation_selected_full_beats": "增强微调 · 验证集选型",
    "enhanced": "基础特征 + MFCC",
    "basic": "基础声学特征",
    "log_mel_2d_cnn": "Log-Mel + 2D CNN",
    "frozen_offline_embeddings": "冻结编码器 · 离线特征",
    "last_transformer_block_and_head": "微调末层与分类头",
    "all_transformer_layers_and_head": "微调全部参数",
}


def count_bars(counts):
    return [(name, value, str(value)) for name, value in counts.most_common(6)]


class HistoryPage(QWidget):
    def __init__(self, service):
        super().__init__()
        self.service = service
        self.player = None
        content, layout = page()
        layout.addWidget(label("识别历史", "title"))
        self.info = label("", "muted", True)
        layout.addWidget(self.info)
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索文件名、课程标签或武器名称")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.refresh)
        self.models = ComboBox()
        self.models.setAccessibleName("历史模型筛选")
        self.models.currentIndexChanged.connect(self.refresh)
        filters.addWidget(self.search, 1)
        filters.addWidget(self.models)
        layout.addLayout(filters)
        self.table = table(
            ("识别时间", "音频文件", "模型", "课程标签", "游戏距离", "模型分数", "库存", "剩余弹量"),
            (157, 218, 170, 76, 80, 81, 70, 80), numeric=(4, 5, 7),
        )
        self.table.setMinimumHeight(215)
        layout.addWidget(self.table, 1)
        charts = QHBoxLayout()
        self.classes = BarChart()
        self.model_counts = BarChart()
        for title, chart in (("课程标签次数", self.classes), ("模型使用次数", self.model_counts)):
            panel, panel_layout = card()
            panel_layout.addWidget(label(title, "section"))
            panel_layout.addWidget(chart)
            charts.addWidget(panel, 1)
        layout.addLayout(charts)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scrolling(content))
        self.refresh()

    def set_player(self, player):
        self.player = player
        self.search.clear()
        self.refresh()

    def refresh(self, *_):
        all_rows = self.service.query(self.player) if self.player else []
        model = self.models.currentData()
        all_models = Counter(row["model"] for row in all_rows)
        self.models.blockSignals(True)
        self.models.clear()
        self.models.addItem("全部模型", None)
        for name in sorted(all_models):
            self.models.addItem(MODEL_NAMES.get(name, name), name)
        self.models.setCurrentIndex(max(self.models.findData(model), 0))
        self.models.blockSignals(False)
        rows = self.service.query(self.player, self.search.text(), self.models.currentData()) if self.player else []
        self.info.setText(
            f"{self.player.username} · 共 {len(all_rows)} 次识别 · {sum(row['inventory_match'] for row in all_rows)} 次库存匹配 · 筛选后 {len(rows)} 条"
            if self.player else ""
        )
        fill_table(self.table, (
            (
                datetime.fromisoformat(row["created_at"]).astimezone().strftime("%Y-%m-%d %H:%M"),
                row["audio_filename"], MODEL_NAMES.get(row["model"], row["model"]), row["label"], row["distance"],
                f"{row['score']:.3f}" if row["score"] is not None else "—",
                ("持有" if row["inventory_match"] else "未持有") if row["weapon_name"] else "无匹配",
                row["ammo_remaining"],
            )
            for row in rows
        ))
        for i, row in enumerate(rows):
            if row["score"] is not None:
                self.table.item(i, 5).setToolTip(f"{row['score_type']}  {row['score']:.3f}")
        self.classes.set_values(count_bars(Counter(row["label"] for row in rows)))
        self.model_counts.set_values(count_bars(Counter(MODEL_NAMES.get(row["model"], row["model"]) for row in rows)))


class MetricsPage(QWidget):
    def __init__(self, root):
        super().__init__()
        self.results_dir = root / "results"
        self.image_source = None
        self.rows = []
        content, layout = page()
        header = QHBoxLayout()
        header.addWidget(label("模型评估", "title"))
        header.addStretch(1)
        update = button("重新读取")
        update.clicked.connect(self.refresh)
        header.addWidget(update)
        layout.addLayout(header)
        self.description = label("", "muted", True)
        layout.addWidget(self.description)

        self.table = table(("模型", "实验设置", "准确率", "宏精确率", "宏召回率", "宏 F1"),
                           (170, 205, 90, 100, 100, 90), numeric=(2, 3, 4, 5))
        layout.addWidget(self.table)
        metrics_bar, metrics_layout = card()
        chart_header = QHBoxLayout()
        chart_header.addWidget(label("固定测试集指标对比", "section"))
        chart_header.addStretch(1)
        self.measure = ComboBox()
        self.measure.setAccessibleName("对比指标")
        for title, key in (("宏 F1", "macro_f1"), ("准确率", "accuracy"),
                           ("宏精确率", "macro_precision"), ("宏召回率", "macro_recall")):
            self.measure.addItem(title, key)
        self.measure.currentIndexChanged.connect(self.show_measure)
        chart_header.addWidget(self.measure)
        metrics_layout.addLayout(chart_header)
        self.bars = BarChart(scale_max=1.0)
        metrics_layout.addWidget(self.bars)
        layout.addWidget(metrics_bar)

        matrix, matrix_layout = card()
        selector = QHBoxLayout()
        selector.addWidget(label("混淆矩阵", "section"))
        selector.addStretch(1)
        self.matrices = ComboBox()
        self.matrices.setAccessibleName("混淆矩阵模型")
        self.matrices.currentIndexChanged.connect(self.show_matrix)
        self.table.itemSelectionChanged.connect(self.select_matrix)
        selector.addWidget(self.matrices)
        self.zoom = button("放大查看")
        self.zoom.setCheckable(True)
        self.zoom.toggled.connect(self.scale_matrix)
        selector.addWidget(self.zoom)
        matrix_layout.addLayout(selector)
        self.image = label("", "muted")
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.image.setMinimumHeight(130)
        matrix_layout.addWidget(self.image)
        layout.addWidget(matrix)
        layout.addStretch(1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scrolling(content))
        self.refresh()

    @staticmethod
    def number(row, name):
        try:
            return float(row.get(name) or "nan")
        except (TypeError, ValueError):
            return float("nan")

    @classmethod
    def percent(cls, row, name):
        value = cls.number(row, name)
        return f"{value:.2%}" if 0 <= value <= 1 else "—"

    def refresh(self, *_):
        source = self.results_dir / "model_comparison.csv"
        try:
            with source.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
        except OSError:
            rows = []
        self.rows = rows
        row_height = self.table.verticalHeader().defaultSectionSize()
        self.table.setFixedHeight(self.table.horizontalHeader().height() + row_height * max(2, len(rows)) + 5)
        self.description.setText("各模型使用同一固定测试集。选择表格中的模型可查看对应的混淆矩阵。" if rows else "暂无统一评估结果。请完成实验并复制 results/ 目录。")
        fill_table(self.table, (
            (
                row.get("model"), VARIANTS.get(row.get("variant"), row.get("variant")),
                *(self.percent(row, metric) for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1")),
            ) for row in rows
        ))
        self.show_measure()
        previous = self.matrices.currentData()
        self.matrices.blockSignals(True)
        self.matrices.clear()
        for path in sorted((self.results_dir / "confusion_matrices").glob("*.png")):
            self.matrices.addItem(MODEL_NAMES.get(path.stem, path.stem.upper()), path)
        if previous is not None:
            index = self.matrices.findData(previous)
            if index >= 0:
                self.matrices.setCurrentIndex(index)
        self.matrices.blockSignals(False)
        self.show_matrix()

    def show_measure(self, *_):
        bars = []
        for row in self.rows:
            value = self.number(row, self.measure.currentData())
            if 0 <= value <= 1:
                bars.append((row.get("model") or "—", value, f"{value:.2%}"))
        self.bars.set_values(bars)

    def select_matrix(self):
        selected = self.table.selectionModel().selectedRows()
        if selected and selected[0].row() < len(self.rows):
            target = self.rows[selected[0].row()].get("id")
            for i in range(self.matrices.count()):
                if self.matrices.itemData(i).stem == target:
                    self.matrices.setCurrentIndex(i)
                    break

    def show_matrix(self, *_):
        path = self.matrices.currentData()
        self.image.clear()
        if path:
            self.image_source = QPixmap(str(path))
            if not self.image_source.isNull():
                self.zoom.setEnabled(True)
                self.scale_matrix()
                return
        self.image_source = None
        self.zoom.setEnabled(False)
        self.image.setText("暂无混淆矩阵图片")

    def scale_matrix(self):
        self.zoom.setText("适应窗口" if self.zoom.isChecked() else "放大查看")
        if self.image_source is None:
            return
        width = max(self.width() - 110, 320)
        if not self.zoom.isChecked():
            ratio = self.image_source.width() / self.image_source.height()
            width = min(width, round(max(self.height() - 110, 400) * ratio))
        dpr = self.devicePixelRatioF()
        pixmap = self.image_source.scaledToWidth(round(width * dpr), Qt.TransformationMode.SmoothTransformation)
        pixmap.setDevicePixelRatio(dpr)
        self.image.setPixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.image_source is not None:
            self.scale_matrix()
