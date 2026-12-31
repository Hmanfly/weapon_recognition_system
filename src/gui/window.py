"""Login and main navigation for the PUBG course desktop application."""

from datetime import datetime
from pathlib import Path
import sqlite3

from PySide6.QtCore import QEvent, QSettings, QSignalBlocker, QSize, Qt
from PySide6.QtGui import QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QHBoxLayout, QMainWindow,
    QStackedWidget, QStatusBar, QVBoxLayout, QWidget,
)

from src.authentication.auth_service import AuthService
from src.management.inventory_service import InventoryService
from src.management.storage import Database
from src.management.weapon_service import WeaponService
from src.services.history_service import HistoryService

from .analysis import AnalysisPage
from .commands import CommandPalette
from .catalog import CatalogPage, InventoryPage
from .reports import HistoryPage, MetricsPage
from .login import LoginPage
from .motion import ContourPanel, PageStack, RailWave, SkinTransition, bind_icon, icon_label, repaint_icon
from .skins import DEFAULT, SKINS, stylesheet
from .tables import fill_table, table
from .widgets import MODEL_NAMES, ComboBox, button, card, label, page, scrolling


PAGES = ("首页", "武器资料", "我的库存", "音频识别", "识别历史", "模型评估")


NAV_ICONS = ("home", "catalog", "box", "audio", "history", "metrics")


class HomePage(QWidget):
    def __init__(self, navigate):
        super().__init__()
        content, layout = page()
        layout.addWidget(label("工作台概览", "title"))
        self.hero = ContourPanel()
        self.hero.setMinimumHeight(166)
        intro = QVBoxLayout(self.hero)
        intro.setContentsMargins(25, 19, 25, 18)
        intro.setSpacing(5)
        intro.addWidget(label("游戏音频识别", "heroTitle"))
        self.subtitle = label("打开课程录音，查看波形与识别结果。", "heroHint")
        intro.addWidget(self.subtitle)
        intro.addSpacing(6)
        launch = button("打开音频识别")
        launch.setObjectName("heroAction")
        bind_icon(launch, "audio", "loginText", 17)
        launch.clicked.connect(lambda: navigate(3))
        intro.addWidget(launch, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.hero)
        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.metrics = {}
        for key, title, mark in (
            ("weapons", "武器资料", "catalog"),
            ("inventory", "我的库存", "box"),
            ("history", "识别记录", "history"),
            ("models", "可用模型", "metrics"),
        ):
            panel, panel_layout = card()
            row = QHBoxLayout()
            row.addWidget(label(title, "eyebrow"))
            row.addStretch(1)
            row.addWidget(icon_label(mark, "cardIcon", "cardTint", 30))
            panel_layout.addLayout(row)
            self.metrics[key] = label("0", "metric")
            panel_layout.addWidget(self.metrics[key])
            cards.addWidget(panel, 1)
        layout.addLayout(cards)
        recent_card, recent_layout = card()
        row = QHBoxLayout()
        row.addWidget(label("最近识别", "section"))
        row.addStretch(1)
        history = button("查看历史")
        history.clicked.connect(lambda: navigate(4))
        row.addWidget(history)
        recent_layout.addLayout(row)
        self.recent = table(("录音文件", "识别结果", "模型", "时间"), (280, 120, 150, 160),
                            empty="你的第一条识别结果会显示在这里")
        self.recent.setFixedHeight(145)
        recent_layout.addWidget(self.recent)
        layout.addWidget(recent_card)
        layout.addStretch(1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scrolling(content))

    def update_counts(self, counts, recent):
        for key, value in counts.items():
            self.metrics[key].setText(str(value))
        fill_table(self.recent, (
            (row["audio_filename"], row["weapon_name"] or row["label"], MODEL_NAMES.get(row["model"], row["model"]),
             datetime.fromisoformat(row["created_at"]).astimezone().strftime("%Y-%m-%d %H:%M"))
            for row in recent[:3]
        ))


class Window(QMainWindow):
    def __init__(self, root: Path, db_path: Path | None = None, workbook: Path | None = None, prediction=None, *, settings=None):
        super().__init__()
        self.root = Path(root).resolve()
        self.setWindowTitle("PUBG 音频识别工作台")
        self.setMinimumSize(960, 640)
        self.resize(1255, 800)
        self.settings = settings if settings is not None else QSettings("PUBGAudioLab", "Workbench")
        self.skin = SKINS.get(self.settings.value("ui/skin", DEFAULT), SKINS[DEFAULT])
        self.setStyleSheet(stylesheet(self.skin.key))
        database = Database(db_path or self.root / "storage" / "app.sqlite3")
        self.auth = AuthService(database)
        self.weapons = WeaponService(database)
        self.inventory = InventoryService(database)
        self.history_service = HistoryService(database)
        self.player = None
        self.workbench_status = QStatusBar(self)
        self.workbench_status.setAccessibleName("工作台状态")
        workbook = workbook or self.find_workbook()
        try:
            count = self.weapons.seed(workbook)
        except (ValueError, OSError, ImportError, sqlite3.Error) as exc:
            self.statusBar().showMessage(f"武器表导入失败 · {exc}")
        else:
            if count:
                self.statusBar().showMessage(f"已导入 {count} 条课程武器资料。")
        if prediction is None:
            from src.services.prediction_service import PredictionService

            prediction = PredictionService(root=self.root)
        self.prediction = prediction

        self.views = QStackedWidget()
        self.login_view = LoginPage(self.auth)
        self.login_view.signed_in.connect(self.sign_in)
        self.login_view.skin_requested.connect(self.change_skin)
        self.views.addWidget(self.login_view)
        self.views.addWidget(self.dashboard())
        self.setCentralWidget(self.views)
        self.skin_transition = SkinTransition(self.views)
        self.apply_skin(self.skin.key)
        self.login_view.username.setFocus()
        self.shortcut = QShortcut(QKeySequence("Ctrl+K"), self)
        self.shortcut.activated.connect(self.open_commands)
        self.apply_motion(self.settings.value("ui/motion", True, type=bool))

    def statusBar(self):
        """Expose the status bar embedded in the workbench's content column."""
        return self.workbench_status

    def find_workbook(self):
        candidates = [
            self.root / "data" / "raw" / "Arms.xlsx",
            self.root / "Arms.xlsx",
            self.root / "data" / "Arms.xlsx",
        ]
        return next((path for path in candidates if path.is_file()), candidates[0])

    def dashboard(self):
        shell = QWidget()
        layout = QHBoxLayout(shell)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        rail = QFrame()
        rail.setObjectName("rail")
        rail.setFixedWidth(186)
        menu = QVBoxLayout(rail)
        menu.setContentsMargins(14, 24, 14, 15)
        menu.setSpacing(5)
        brand = QHBoxLayout()
        brand.setSpacing(9)
        brand.addWidget(icon_label("audio", "loginText", "loginButton", 39))
        words = QVBoxLayout()
        words.setSpacing(0)
        words.addWidget(label("声谱工作台", "brand"))
        words.addWidget(label("PUBG AUDIO LAB", "wordmark"))
        brand.addLayout(words)
        brand.addStretch(1)
        menu.addLayout(brand)
        self.rail_wave = RailWave()
        menu.addWidget(self.rail_wave)
        shortcut_text = QKeySequence("Ctrl+K").toString(QKeySequence.SequenceFormat.NativeText)
        launch = button(f"快捷指令    {shortcut_text}")
        launch.setObjectName("commandLaunch")
        launch.clicked.connect(self.open_commands)
        menu.addWidget(launch)
        menu.addSpacing(6)
        self.navigation = QButtonGroup(self)
        self.navigation.idClicked.connect(self.navigate)
        for index, title in enumerate(PAGES):
            if index in (0, 3):
                if index:
                    menu.addSpacing(12)
                menu.addWidget(label("工作空间" if index == 0 else "音频实验", "railLabel"))
            nav = button(title)
            nav.setObjectName("nav")
            bind_icon(nav, NAV_ICONS[index], "railInk", 18)
            nav.setIconSize(QSize(18, 18))
            nav.setCheckable(True)
            self.navigation.addButton(nav, index)
            menu.addWidget(nav)
        menu.addStretch(1)
        skin_heading = QHBoxLayout()
        skin_heading.setContentsMargins(1, 0, 1, 0)
        skin_heading.setSpacing(6)
        skin_heading.addWidget(icon_label("motion", "railDim", None, 14))
        skin_heading.addWidget(label("界面皮肤", "railLabel"))
        skin_heading.addStretch(1)
        menu.addLayout(skin_heading)
        self.skin_combo = ComboBox()
        self.skin_combo.setObjectName("railSkin")
        self.skin_combo.setAccessibleName("界面皮肤")
        self.skin_combo.setToolTip("切换界面皮肤")
        self.skin_combo.view().setObjectName("railSkinPopup")
        for key, skin in SKINS.items():
            self.skin_combo.addItem(skin.name, key)
        self.skin_combo.currentIndexChanged.connect(lambda: self.change_skin(self.skin_combo.currentData()))
        menu.addWidget(self.skin_combo)
        self.motion_button = button("界面动效")
        self.motion_button.setObjectName("railAction")
        self.motion_button.setCheckable(True)
        bind_icon(self.motion_button, "motion", "railDim", 17)
        self.motion_button.clicked.connect(self.change_motion)
        menu.addWidget(self.motion_button)
        menu.addSpacing(9)
        menu.addWidget(label("当前玩家", "railLabel"))
        self.identity = label("", "identity", True)
        self.identity.setMaximumWidth(153)
        menu.addWidget(self.identity)
        logout = button("退出 / 切换玩家")
        logout.setObjectName("railAction")
        bind_icon(logout, "logout", "railDim", 17)
        logout.clicked.connect(self.sign_out)
        menu.addWidget(logout)
        layout.addWidget(rail)

        self.pages = PageStack()
        self.home = HomePage(self.navigate)
        self.catalog = CatalogPage(self.weapons, self.refresh_data)
        self.inventory_page = InventoryPage(self.weapons, self.inventory, self.refresh_data)
        self.analysis = AnalysisPage(self.root, self.prediction, self.weapons, self.inventory, self.history_service)
        self.history = HistoryPage(self.history_service)
        self.metrics = MetricsPage(self.root)
        for widget in (self.home, self.catalog, self.inventory_page, self.analysis, self.history, self.metrics):
            self.pages.addWidget(widget)
        self.analysis.completed.connect(self.refresh_data)
        content = QVBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(0)
        content.addWidget(self.pages, 1)
        content.addWidget(self.workbench_status)
        layout.addLayout(content, 1)
        return shell

    def apply_skin(self, key):
        self.skin = SKINS.get(key, SKINS[DEFAULT])
        self.pages.clear_transition()
        roles = QPalette.ColorRole
        palette = self.palette()
        for role, token in ((roles.Window, "canvas"), (roles.WindowText, "ink"), (roles.Text, "ink"),
                            (roles.PlaceholderText, "muted"), (roles.Base, "surface"), (roles.Button, "surface"),
                            (roles.ButtonText, "ink"), (roles.Highlight, "selected"), (roles.HighlightedText, "ink")):
            palette.setColor(role, self.skin.color(token))
        self.setPalette(palette)
        self.login_view.apply_skin(self.skin.key)
        with QSignalBlocker(self.skin_combo):
            self.skin_combo.setCurrentIndex(self.skin_combo.findData(self.skin.key))
        self.setStyleSheet(stylesheet(self.skin.key))
        for widget in self.findChildren(QWidget):
            if hasattr(widget, "skin_icon"):
                repaint_icon(widget)
        self.update()

    def change_skin(self, key):
        if key in SKINS and key != self.skin.key:
            self.skin_transition.clear()
            snapshot = self.views.grab() if self.views.isVisible() else None
            self.apply_skin(key)
            self.settings.setValue("ui/skin", key)
            self.skin_transition.start(snapshot, self.skin.color("primary"))

    def change_motion(self, enabled):
        self.settings.setValue("ui/motion", enabled)
        self.apply_motion(enabled)

    def apply_motion(self, enabled):
        self.motion_button.setChecked(enabled)
        self.motion_button.setText("动效已开启" if enabled else "动效已关闭")
        self.pages.motion_enabled = enabled
        self.pages.clear_transition()
        self.rail_wave.set_motion(enabled)
        self.home.hero.set_motion(enabled)
        self.login_view.art.set_motion(enabled)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, "home"):
            for art in (self.rail_wave, self.home.hero, self.login_view.art):
                art.sync_timer()

    def open_commands(self):
        if not self.player:
            return
        aliases = ("home dashboard", "catalog", "inventory", "audio", "history", "metrics")
        commands = [
            (title, aliases[i], lambda index=i: self.navigate(index))
            for i, title in enumerate(PAGES)
        ]

        def choose_audio():
            self.navigate(3)
            self.analysis.choose()

        if not self.analysis.running:
            commands.append(("打开 MP3 文件", "选择 录音 导入 open", choose_audio))
        for name, keywords, mode in (("查看时频图", "频谱 声谱 spectrogram", 0),
                                     ("查看 FFT 频谱", "幅度 频域 spectrum", 1)):
            def show(mode=mode):
                self.navigate(3)
                self.analysis.set_frequency_view(mode)
            commands.append((name, keywords, show))
        palette = CommandPalette(commands, self)
        if palette.exec() and palette.chosen is not None:
            palette.chosen()
        palette.deleteLater()

    def sign_in(self, player):
        self.player = player
        self.identity.setText(player.username)
        self.inventory_page.set_player(player)
        self.history.set_player(player)
        self.analysis.set_player(player)
        self.refresh_data()
        self.navigate(0)
        self.views.setCurrentIndex(1)

    def sign_out(self):
        self.player = None
        self.inventory_page.set_player(None)
        self.history.set_player(None)
        self.analysis.set_player(None)
        self.identity.clear()
        self.views.setCurrentIndex(0)
        self.login_view.reset()

    def navigate(self, index):
        target = self.navigation.button(index)
        if self.focusWidget() in self.navigation.buttons():
            target.setFocus()
        target.setChecked(True)
        self.pages.go(index)
        if index == 3 and not self.analysis.running:
            self.analysis.refresh_models()
        if index == 5:
            self.metrics.refresh()

    def refresh_data(self):
        self.catalog.refresh()
        self.inventory_page.refresh()
        self.history.refresh()
        if self.player:
            recent = self.history_service.query(self.player)
            self.home.update_counts({
                "weapons": len(self.weapons.list()),
                "inventory": len(self.inventory.list(self.player)),
                "history": len(recent),
                "models": sum(self.analysis.model_combo.itemData(i) is not None for i in range(self.analysis.model_combo.count())),
            }, recent)
