"""Offscreen UI integration with an injected predictor. Real model tests are independent."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLineEdit

from src.gui import analysis
from src.gui.window import Window
from test_management import write_workbook


class StubPredictor:
    def __init__(self):
        self.calls = []
        self.available = ["knn", "svm"]

    def available_models(self):
        return self.available

    def predict(self, path, model, top_k):
        self.calls.append((path, model, top_k))
        if path.name == "broken.mp3":
            raise ValueError("损坏音频")
        return {
            "label": "m4", "score": 0.7, "score_type": "未校准分数",
            "distance": "50m", "distance_score": 0.8,
            "similar": [{"path": "sample.mp3", "label": "m4", "direction": "back", "distance": "50m", "similarity": 0.9}],
        }


def wait(app, condition, timeout=6):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("GUI operation did not complete")


def test_catalog_sort_controls(tmp_path):
    app = QApplication.instance() or QApplication([])
    workbook = write_workbook(tmp_path / "Arms.xlsx", extended=True)
    window = Window(tmp_path, workbook=workbook, prediction=StubPredictor())
    try:
        page = window.catalog
        page.categories.setCurrentText("PUBG")
        assert page.categories.currentData() == "PUBG"
        for title, first in (("名称", "98K"), ("伤害", "M416"), ("射速", "98K")):
            page.sort.setCurrentText(title)
            for direction in ("升序", "降序"):
                page.direction.setCurrentText(direction)
                app.processEvents()
                names = [page.table.item(i, 0).text() for i in range(page.table.rowCount())]
                assert names == [item.name for item in page.rows]
                assert len(names) == 2 and names[0 if direction == "升序" else 1] == first
        assert page.table.item(0, 3).text() == "700"
        page.search.setText("98")
        assert page.table.rowCount() == 1 and page.table.item(0, 3).text() == "39"
    finally:
        window.close()


def test_desktop_sign_in_inventory_inference_and_account_switch(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    predictor = StubPredictor()
    window = Window(tmp_path, workbook=write_workbook(tmp_path / "Arms.xlsx"), prediction=predictor)
    window.show()
    x = np.linspace(0, 1, 201)
    monkeypatch.setattr(analysis, "load_plots", lambda _: (x, np.sin(x * 10), x * 6000, x * -50, analysis.spectrogram_db(np.sin(x * 10)), 1., 200))
    try:
        login = window.login_view
        assert login.password.echoMode() == QLineEdit.EchoMode.Password
        login.username.setText("演示一")
        login.password.setText("password-demo-1")
        login.sign_in()
        assert "账号或密码错误" in login.status.text()
        login.register()
        assert window.views.currentIndex() == 1
        window.navigate(2)
        inventory = window.inventory_page
        weapon = window.weapons.match("m4")
        inventory.add_weapon.setCurrentIndex(inventory.add_weapon.findData(weapon.id))
        assert inventory.add_button.isEnabled()
        inventory.add_button.click()
        assert inventory.table.rowCount() == 1
        inventory.table.selectRow(0)
        inventory.loaded.setText("-1")
        inventory.save_button.click()
        assert "必须是" in inventory.status.text()
        inventory.loaded.setText("15")
        inventory.save_button.click()

        window.navigate(3)
        audio_page = window.analysis
        non_audio = tmp_path / "wrong.txt"
        non_audio.touch()
        audio_page.set_file(non_audio)
        assert "请选择有效的 MP3 文件" in audio_page.status.text()
        example = tmp_path / "course-example.mp3"
        example.touch()
        audio_page.set_file(example)
        wait(app, lambda: not audio_page.plot_pending)
        assert audio_page.wave.values is not None
        audio_page.model_combo.setCurrentIndex(audio_page.model_combo.findData("svm"))
        audio_page.run_button.click()
        wait(app, lambda: not audio_page.running)
        assert predictor.calls == [(example, "svm", 5)]
        assert audio_page.result_title.text() == "M416"
        assert "105" in audio_page.result_text.text()
        assert "50m" in audio_page.distance_value.text()
        assert audio_page.retrieval.rowCount() == 1
        window.navigate(4)
        assert window.history.table.rowCount() == 1

        window.navigate(3)
        broken = tmp_path / "broken.mp3"
        broken.touch()
        audio_page.set_file(broken)
        wait(app, lambda: not audio_page.plot_pending)
        audio_page.run_button.click()
        wait(app, lambda: not audio_page.running)
        assert "损坏音频" in audio_page.status.text()
        predictor.available = []
        audio_page.refresh_models()
        assert not audio_page.run_button.isEnabled()
        assert audio_page.model_combo.currentText() == "暂无模型文件"

        window.sign_out()
        login.username.setText("演示二")
        login.password.setText("password-demo-2")
        login.register()
        assert window.inventory_page.table.rowCount() == 0
        assert window.history.table.rowCount() == 0
        window.sign_out()
        login.username.setText("演示一")
        login.password.setText("password-demo-1")
        login.sign_in()
        assert window.inventory_page.table.rowCount() == 1
        assert window.history.table.rowCount() == 1
    finally:
        window.analysis.pool.waitForDone(6000)
        window.close()
        app.processEvents()


def test_table_alignment_and_width_after_refresh_and_resize():
    from PySide6.QtCore import Qt
    from src.gui.tables import fill_table, table

    app = QApplication.instance() or QApplication([])
    grid = table(("录音文件", "模型分数", "标签"), (205, 90, 85), numeric=(1,))
    try:
        grid.show()
        for width, count in [(780, 3), (460, 30), (620, 1), (125, 2)]:
            grid.resize(width, 180)
            fill_table(grid, (("example.mp3", f"{n:.3f}", "m4") for n in range(count)))
            app.processEvents()
            grid.horizontalScrollBar().setValue(grid.horizontalScrollBar().maximum())
            header = grid.horizontalHeader()
            for col in range(grid.columnCount()):
                align = Qt.AlignmentFlag.AlignRight if col == 1 else Qt.AlignmentFlag.AlignLeft
                header_align = grid.horizontalHeaderItem(col).textAlignment()
                assert header_align == grid.item(0, col).textAlignment()
                assert header_align & align
                cell = grid.visualItemRect(grid.item(0, col))
                assert cell.x() == header.sectionViewportPosition(col)
                assert cell.width() == header.sectionSize(col)
            if width >= 460:
                assert header.length() == grid.viewport().width()
            else:
                assert grid.horizontalScrollBar().maximum() > 0
    finally:
        grid.close()


def test_motion_and_audio_inspection(tmp_path):
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QBoxLayout

    app = QApplication.instance() or QApplication([])
    window = Window(tmp_path, workbook=write_workbook(tmp_path / "Arms.xlsx"), prediction=StubPredictor())
    try:
        window.show()
        login = window.login_view
        login.username.setText("界面测试")
        login.password.setText("password-for-ui")
        login.register()
        window.apply_motion(True)
        window.navigate(1)
        assert window.pages.overlay.isVisible()
        window.navigate(4)
        wait(app, lambda: not window.pages.overlay.isVisible())
        assert window.pages.currentWidget() is window.history
        window.apply_motion(False)
        window.navigate(3)
        assert not window.pages.overlay.isVisible()
        for width, direction in [(960, QBoxLayout.Direction.TopToBottom), (1310, QBoxLayout.Direction.LeftToRight)]:
            window.resize(width, 740)
            app.processEvents()
            assert window.analysis.results_layout.direction() == direction
        source = tmp_path / "sample.mp3"
        source.touch()
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(source))])
        assert window.analysis.dropped_audio(mime) == source
        mime.setUrls([QUrl("https://example.org/sample.mp3")])
        assert window.analysis.dropped_audio(mime) is None
        chart = window.analysis.wave
        times = np.linspace(0, 4, 401)
        chart.set_values(times, np.sin(times))
        QTest.mouseMove(chart, chart.plot_rect().center().toPoint())
        wait(app, lambda: chart.hover_index is not None)
        assert abs(times[chart.hover_index] - 2) < .05
        chart.set_play_seconds(1.5)
        assert chart.grab().width() > 0
        chart.clear()
        assert chart.play_seconds is None and chart.hover_index is None
    finally:
        window.close()


def test_model_measure_and_matrix_follow_saved_results(tmp_path):
    from PySide6.QtGui import QColor, QPixmap
    from src.gui.reports import MetricsPage

    app = QApplication.instance() or QApplication([])
    directory = tmp_path / "results"
    matrices = directory / "confusion_matrices"
    matrices.mkdir(parents=True)
    (directory / "model_comparison.csv").write_text(
        "id,model,variant,accuracy,macro_f1\nknn,KNN,basic,0.61,0.53\ncnn,CNN,log_mel_2d_cnn,0.91,0.88\n",
        encoding="utf-8",
    )
    for key in ("cnn", "knn"):
        image = QPixmap(50, 50)
        image.fill(QColor("#674293"))
        assert image.save(str(matrices / f"{key}.png"))
    page = MetricsPage(tmp_path)
    try:
        page.resize(1000, 680)
        page.show()
        app.processEvents()
        initial = page.image.pixmap().deviceIndependentSize().width()
        page.zoom.click()
        assert page.image.pixmap().deviceIndependentSize().width() > initial
        page.table.selectRow(0)
        assert page.matrices.currentData().stem == "knn"
        page.zoom.click()
        assert page.image.pixmap().deviceIndependentSize().width() == initial
        page.table.selectRow(1)
        assert page.matrices.currentData().stem == "cnn"
        page.measure.setCurrentIndex(page.measure.findData("accuracy"))
        assert [bar[1] for bar in page.bars.values] == [.61, .91]
        assert page.table.item(1, 5).text() == "88.00%"
    finally:
        page.close()


def test_ambient_lifecycle_and_keyboard_commands(tmp_path):
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtTest import QTest
    from src.gui.commands import CommandPalette

    app = QApplication.instance() or QApplication([])
    window = Window(tmp_path, workbook=write_workbook(tmp_path / "Arms.xlsx"), prediction=StubPredictor())
    try:
        window.apply_motion(True)
        window.show()
        login = window.login_view
        wait(app, lambda: login.art.phase > 0)
        login.username.setText("动效测试")
        login.password.setText("password-for-ui")
        login.register()
        wait(app, lambda: window.home.hero.phase > 0 and window.rail_wave.phase > 0)
        assert not login.art.timer.isActive()
        window.navigate(1)
        assert not window.home.hero.timer.isActive() and window.rail_wave.timer.isActive()
        old_phase = window.rail_wave.phase
        wait(app, lambda: old_phase != window.rail_wave.phase)
        picked = []
        def select_fft():
            dialog = app.activeModalWidget()
            if not isinstance(dialog, CommandPalette):
                return
            dialog.search.setText("找不到此指令")
            picked.append(dialog.list.count())
            dialog.search.setText("FFT")
            QTest.keyClick(dialog.search, Qt.Key.Key_Return)
        QTimer.singleShot(60, select_fft)
        QTimer.singleShot(1500, lambda: app.activeModalWidget().reject() if app.activeModalWidget() else None)
        window.open_commands()
        assert picked == [0]
        assert window.pages.currentWidget() is window.analysis
        assert window.analysis.frequency_stack.currentIndex() == 1
        window.apply_motion(False)
        assert not window.rail_wave.timer.isActive()
        window.apply_motion(True)
        window.hide()
        assert not window.rail_wave.timer.isActive()
    finally:
        window.close()


def test_time_frequency_values_and_click():
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from src.gui.spectrogram import Spectrogram, spectrogram_db

    app = QApplication.instance() or QApplication([])
    rate = 16000
    signal = np.zeros(rate, dtype=np.float32)
    signal[rate//2:] = .5*np.sin(2*np.pi*1000*np.arange(rate//2)/rate)
    levels = spectrogram_db(signal, max_columns=42)
    assert levels.shape == (42, 257)
    assert levels[:18].max() < -100
    assert levels[30].argmax() == 32
    assert abs(levels[30, 32] - 20*np.log10(.5)) < .1
    assert spectrogram_db(np.zeros(1)).shape == (1, 257)
    view = Spectrogram()
    view.resize(430, 180)
    view.set_data(levels, 1., rate)
    clicked = []
    view.seek_requested.connect(clicked.append)
    try:
        view.show()
        app.processEvents()
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=view.plot_rect().center().toPoint())
        assert clicked == pytest.approx([.5], abs=.005)
        view.clear()
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=view.plot_rect().center().toPoint())
        assert len(clicked) == 1
    finally:
        view.close()


def test_skins_cover_window_preserve_session_and_persist(tmp_path):
    from PySide6.QtCore import QPoint, QSettings
    from PySide6.QtWidgets import QFrame
    from src.gui.skins import SKINS

    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    settings.setValue("ui/skin", "retired_skin")
    workbook = write_workbook(tmp_path / "Arms.xlsx")

    def open_window():
        window = Window(tmp_path, workbook=workbook, prediction=StubPredictor(), settings=settings)
        window.resize(960, 640)
        window.show()
        app.processEvents()
        return window

    win = open_window()
    try:
        assert win.skin.key == "prism"
        assert [win.skin_combo.itemText(i) for i in range(win.skin_combo.count())] == [skin.name for skin in SKINS.values()]
        assert win.skin_combo.view().objectName() == "railSkinPopup"
        login = win.login_view
        login.username.setText("换肤测试")
        login.password.setText("temporary-skin-password")
        for i, key in enumerate(SKINS):
            login.swatches.button(i).click()
            app.processEvents()
            if key != "prism":
                assert win.skin_transition.isVisible()
                wait(app, lambda: not win.skin_transition.isVisible())
            assert win.skin.key == win.skin_combo.currentData() == key
            assert login.art.geometry().united(login.form.geometry()) == login.rect()
            assert not login.art.geometry().intersects(login.form.geometry())
            assert login.height() == win.height()
            assert login.username.text() == "换肤测试" and login.password.text() == "temporary-skin-password"
        login.register()
        win.navigate(3)
        win.apply_motion(False)
        chart = win.analysis
        x = np.linspace(0, 1, 256)
        chart.wave.set_values(x, np.sin(6*x))
        levels = np.arange(-64, 0, dtype=float).reshape(8, 8)
        chart.heatmap.set_data(levels, 1., 16000)
        chart.wave.set_play_seconds(.31)
        palettes = []
        for key in SKINS:
            win.skin_combo.setCurrentIndex(win.skin_combo.findData(key))
            app.processEvents()
            chart.wave.grab()
            chart.heatmap.grab()
            assert chart.heatmap.levels is levels
            assert chart.wave.play_seconds == .31
            assert chart.heatmap.image_skin == chart.wave._layer_skin == key
            assert win.pages.currentWidget() is chart and win.player.username == "换肤测试"
            assert not win.rail_wave.timer.isActive()
            palettes.append(tuple(chart.heatmap.image.colorTable()))
        assert len(set(palettes)) == 3
        # Status messages share the right column, even at the window's last row.
        rail = win.findChild(QFrame, "rail")
        status = win.statusBar()
        status.showMessage("正在检查界面布局")
        for key, size in (("prism", (960, 640)), ("vinyl", (1255, 800))):
            win.apply_skin(key)
            win.skin_transition.clear()
            win.resize(*size)
            app.processEvents()
            assert status.isVisible() and status.currentMessage() == "正在检查界面布局"
            assert status.mapTo(win, QPoint()).x() == rail.width()
            assert rail.mapTo(win, rail.rect().bottomRight()).y() == win.height() - 1
            footer = win.grab().toImage()
            ratio = footer.devicePixelRatio()
            for x, role in ((rail.width() - 2, "rail"), (rail.width() + 2, "canvas")):
                assert footer.pixelColor(int(x * ratio), footer.height() - 2) == SKINS[key].color(role)
        win.sign_out()
        assert not status.isVisible() and login.height() == win.height()
        assert login.swatches.checkedId() == list(SKINS).index("vinyl")
        assert login.password.text() == ""
    finally:
        win.close()
    restored = open_window()
    try:
        assert restored.skin.key == "vinyl" and restored.login_view.swatches.checkedId() == 2
    finally:
        restored.close()
