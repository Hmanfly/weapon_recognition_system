"""Full-bleed login cover, paired with the active workbench skin."""

import sqlite3

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QBoxLayout, QButtonGroup, QFrame, QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

from .artwork import draw_pane
from .motion import ContourPanel, icon, icon_label
from .skins import SKINS
from .widgets import button, label


class FormPane(QFrame):
    def paintEvent(self, event):
        super().paintEvent(event)
        draw_pane(self)


class LoginPage(QWidget):
    signed_in = Signal(object)
    skin_requested = Signal(str)

    def __init__(self, auth):
        super().__init__()
        self.auth = auth
        self.split = QHBoxLayout(self)
        self.split.setContentsMargins(0, 0, 0, 0)
        self.split.setSpacing(0)
        self.art = ContourPanel(full=True)
        self.cover = QVBoxLayout(self.art)
        self.cover.setContentsMargins(44, 32, 36, 28)
        self.cover.setSpacing(8)
        brand = QHBoxLayout()
        brand.addWidget(icon_label("audio", "loginText", "loginButton", 35))
        brand.addWidget(label("PUBG  /  AUDIO LAB", "coverBrand"))
        brand.addStretch(1)
        self.cover.addLayout(brand)
        self.cover.addSpacing(25)
        self.cover_title = label("游戏音频\n识别工作台", "coverTitle")
        self.cover.addWidget(self.cover_title)
        self.cover.addWidget(label("录音分析、模型评估与个人库存", "coverCaption"))
        self.cover.addStretch(1)

        self.cover.addWidget(label("界面皮肤", "skinLabel"))
        self.swatches = QButtonGroup(self)
        choices = QHBoxLayout()
        choices.setSpacing(7)
        for index, (key, skin) in enumerate(SKINS.items()):
            swatch = button(skin.name)
            swatch.setObjectName("swatch")
            swatch.setCheckable(True)
            swatch.setAccessibleName(f"切换到{skin.name}皮肤")
            swatch.setIcon(icon("audio", skin.colors["loginText"], 15, background=skin.colors["loginButton"]))
            self.swatches.addButton(swatch, index)
            swatch.clicked.connect(lambda checked=False, key=key: self.skin_requested.emit(key))
            choices.addWidget(swatch)
        choices.addStretch(1)
        self.cover.addLayout(choices)
        self.split.addWidget(self.art, 8)

        self.form = FormPane()
        self.form.setObjectName("loginPane")
        self.form.setMinimumWidth(320)
        self.fields = QVBoxLayout(self.form)
        self.fields.setContentsMargins(36, 24, 36, 24)
        self.fields.setSpacing(9)
        self.fields.addStretch(1)
        self.fields.addWidget(label("登录工作台", "loginTitle"))
        self.fields.addWidget(label("使用已有账号登录，或以学号注册。", "loginHint", True))
        self.fields.addSpacing(17)
        self.username = QLineEdit()
        self.username.setObjectName("username")
        self.username.setAccessibleName("玩家账号")
        self.username.setPlaceholderText("输入玩家账号")
        self.username.setMaxLength(40)
        self.password = QLineEdit()
        self.password.setObjectName("password")
        self.password.setAccessibleName("玩家密码")
        self.password.setPlaceholderText("输入密码")
        self.password.setMaxLength(256)
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.username.returnPressed.connect(self.password.setFocus)
        self.password.returnPressed.connect(self.sign_in)
        for text, control in (("账号", self.username), ("密码", self.password)):
            caption = label(text, "loginField")
            caption.setBuddy(control)
            self.fields.addWidget(caption)
            self.fields.addWidget(control)
        self.fields.addSpacing(10)
        login = button("登录")
        login.setObjectName("loginSubmit")
        login.clicked.connect(self.sign_in)
        register = button("注册账号")
        register.setObjectName("loginRegister")
        register.clicked.connect(self.register)
        self.fields.addWidget(login)
        self.fields.addWidget(register)
        self.status = label("", "loginError", True)
        self.status.setMinimumHeight(32)
        self.fields.addWidget(self.status)
        self.fields.addStretch(1)
        self.split.addWidget(self.form, 5)
        QWidget.setTabOrder(self.username, self.password)
        QWidget.setTabOrder(self.password, login)
        QWidget.setTabOrder(login, register)
        self.setFocusProxy(self.username)

    def apply_skin(self, key):
        self.swatches.button(list(SKINS).index(key)).setChecked(True)
        for editor in (self.username, self.password):
            palette = editor.palette()
            palette.setColor(QPalette.ColorRole.PlaceholderText, SKINS[key].color("paneDim"))
            editor.setPalette(palette)
        self.split.setDirection(QBoxLayout.Direction.RightToLeft if key == "vinyl" else QBoxLayout.Direction.LeftToRight)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        small = event.size().width() < 1080
        self.cover_title.setStyleSheet("font-size: 45px" if small else "")
        side = 26 if small else 44
        self.cover.setContentsMargins(side, 24 if small else 34, side, 24 if small else 34)
        self.fields.setContentsMargins(side, 22, side, 22)

    def reset(self):
        self.password.clear()
        self.status.clear()
        self.username.setFocus()

    def register(self):
        self.submit(self.auth.register)

    def sign_in(self):
        self.submit(self.auth.login)

    def submit(self, action):
        try:
            player = action(self.username.text(), self.password.text())
        except (ValueError, sqlite3.Error) as exc:
            self.status.setText(str(exc))
            self.password.setFocus()
            return
        self.password.clear()
        self.status.clear()
        self.signed_in.emit(player)
