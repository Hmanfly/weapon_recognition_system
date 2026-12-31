"""Audio selection, background inference, plots and local course playback."""

from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, QUrl, Signal, Slot
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QBoxLayout, QButtonGroup, QFileDialog, QHBoxLayout, QStackedWidget, QWidget

from src.management.player import Player
from src.services.inference_pipeline import InferencePipeline

from .motion import bind_icon
from .spectrogram import Spectrogram, spectrogram_db
from .tables import fill_table, table
from .widgets import MODEL_NAMES, ComboBox, AudioChart, button, card, format_number, label, page, scrolling, select_row


class TaskSignals(QObject):
    success = Signal(object, object)
    failure = Signal(object, str)
    finished = Signal(object)


class Task(QRunnable):
    def __init__(self, key, operation):
        super().__init__()
        self.key = key
        self.operation = operation
        self.signals = TaskSignals()

    def run(self):
        try:
            result = self.operation()
        except Exception as exc:
            self.signals.failure.emit(self.key, str(exc) or type(exc).__name__)
        else:
            self.signals.success.emit(self.key, result)
        finally:
            self.signals.finished.emit(self)


def load_plots(path: Path):
    from src.audio import SR, load_audio, waveform_spectrum

    samples = load_audio(path)
    return (*waveform_spectrum(samples), spectrogram_db(samples), len(samples)/SR, SR)


class AnalysisPage(QWidget):
    completed = Signal()

    def __init__(self, root: Path, prediction, weapons, inventory, history):
        super().__init__()
        self.setAcceptDrops(True)
        self.root = root
        self.prediction = prediction
        self.pipeline = InferencePipeline(prediction, weapons, inventory, history)
        self.player = None
        self.path = None
        self.generation = 0
        self.running = False
        self.plot_pending = False
        self.pending_seek = None
        self.similar_results = []
        self.tasks = set()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self.output = QAudioOutput(self)
        self.output.setVolume(0.65)
        self.media = QMediaPlayer(self)
        self.media.setAudioOutput(self.output)
        self.media.errorOccurred.connect(self._play_error)
        self.media.playbackStateChanged.connect(self._sync_play)

        view, layout = page()
        layout.addWidget(label("音频识别", "title"))
        layout.addWidget(label("选择或拖入课程 MP3。点击波形或时频图可从该处试听，悬停可查看读数。", "muted"))
        controls, controls_layout = card()
        toolbar = QHBoxLayout()
        self.choose_button = button("选择 MP3")
        self.choose_button.setObjectName("chooseAudio")
        bind_icon(self.choose_button, "file", "primary", 16)
        self.choose_button.clicked.connect(self.choose)
        self.play_button = button("播放")
        bind_icon(self.play_button, "play", "muted", 14)
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self.toggle_play)
        self.rate = ComboBox()
        self.rate.setObjectName("playRate")
        self.rate.setAccessibleName("试听速度")
        self.rate.setToolTip("试听速度")
        for speed in (.5, .75, 1., 1.25, 1.5):
            self.rate.addItem(f"{speed:g}×" if speed != 1 else "1× 原速", speed)
        self.rate.setCurrentIndex(2)
        self.rate.currentIndexChanged.connect(lambda: self.media.setPlaybackRate(self.rate.currentData()))
        self.model_combo = ComboBox()
        self.model_combo.setAccessibleName("识别模型")
        self.model_combo.currentIndexChanged.connect(self._sync)
        self.run_button = button("开始识别", primary=True)
        self.run_button.clicked.connect(self.run)
        toolbar.addWidget(self.choose_button)
        toolbar.addWidget(self.play_button)
        toolbar.addWidget(self.rate)
        toolbar.addStretch(1)
        toolbar.addWidget(label("识别模型", "muted"))
        toolbar.addWidget(self.model_combo)
        toolbar.addWidget(self.run_button)
        controls_layout.addLayout(toolbar)
        self.file_label = label("尚未选择音频", "filePath", True)
        self.file_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        file_row = QHBoxLayout()
        file_row.addWidget(self.file_label, 1)
        self.status = label("", "status", True)
        self.status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        file_row.addWidget(self.status, 1)
        controls_layout.addLayout(file_row)
        layout.addWidget(controls)

        charts = self.charts_layout = QHBoxLayout()
        self.wave = AudioChart("秒", bipolar=True)
        self.spectrum = AudioChart("Hz")
        self.peak_level = label("", "plotValue")
        wave_panel, wave_layout = card("plot")
        heading = QHBoxLayout()
        heading.addWidget(label("时域波形", "section"))
        heading.addStretch(1)
        heading.addWidget(self.peak_level)
        wave_layout.addLayout(heading)
        wave_layout.addWidget(self.wave)
        charts.addWidget(wave_panel, 1)

        freq_panel, freq_layout = card("plot")
        heading = QHBoxLayout()
        heading.addWidget(label("频域分析", "section"))
        heading.addStretch(1)
        self.frequency_tabs = QButtonGroup(self)
        self.heatmap = Spectrogram()
        self.frequency_stack = QStackedWidget()
        self.frequency_stack.setObjectName("frequencyStack")
        for i, (title, plot) in enumerate((("时频图", self.heatmap), ("FFT", self.spectrum))):
            tab = button(title)
            tab.setObjectName("plotTab")
            tab.setCheckable(True)
            self.frequency_tabs.addButton(tab, i)
            heading.addWidget(tab)
            self.frequency_stack.addWidget(plot)
        self.frequency_tabs.idClicked.connect(self.set_frequency_view)
        self.frequency_tabs.button(0).setChecked(True)
        freq_layout.addLayout(heading)
        freq_layout.addWidget(self.frequency_stack)
        charts.addWidget(freq_panel, 1)
        self.wave.seek_requested.connect(self.seek_original)
        self.heatmap.seek_requested.connect(self.seek_original)
        for signal in (self.media.durationChanged, self.media.seekableChanged,
                       self.media.mediaStatusChanged, self.media.playbackStateChanged):
            signal.connect(self.finish_seek, Qt.ConnectionType.QueuedConnection)
        layout.addLayout(charts)

        self.media.positionChanged.connect(self.sync_cursor)
        self.media.sourceChanged.connect(self.sync_cursor)
        panels = self.results_layout = QHBoxLayout()
        prediction_panel, prediction_layout = card()
        prediction_layout.addWidget(label("识别与库存匹配", "section"))
        self.result_title = label("等待识别", "metric", True)
        self.result_text = label("识别完成后显示模型分数、游戏库存与弹量。", "muted", True)
        self.distance_title = label("游戏内距离", "section")
        self.distance_value = label("—", "muted", True)
        prediction_layout.addWidget(self.result_title)
        prediction_layout.addWidget(self.result_text)
        prediction_layout.addSpacing(7)
        prediction_layout.addWidget(self.distance_title)
        prediction_layout.addWidget(self.distance_value)
        prediction_layout.addStretch(1)
        panels.addWidget(prediction_panel, 4)

        retrieval_panel, retrieval_layout = card()
        search_header = QHBoxLayout()
        search_header.addWidget(label("相似课程音频", "section"))
        search_header.addStretch(1)
        self.play_similar_button = button("播放选中")
        self.play_similar_button.setEnabled(False)
        self.play_similar_button.clicked.connect(self.play_similar)
        search_header.addWidget(self.play_similar_button)
        retrieval_layout.addLayout(search_header)
        self.retrieval = table(("文件", "标签", "距离", "方向", "余弦相似度"), (252, 55, 65, 67, 106),
                               numeric=(2, 4), empty="识别完成后显示相似录音")
        self.retrieval.setMinimumHeight(214)
        self.retrieval.itemSelectionChanged.connect(self._sync)
        self.retrieval.cellDoubleClicked.connect(lambda *_: self.play_similar())
        retrieval_layout.addWidget(self.retrieval)
        panels.addWidget(retrieval_panel, 8)
        layout.addLayout(panels)
        layout.addStretch(1)
        self._sync()

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scrolling(view))

    def set_frequency_view(self, mode):
        self.frequency_stack.setCurrentIndex(mode)
        self.frequency_tabs.button(mode).setChecked(True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        horizontal = QBoxLayout.Direction.LeftToRight
        vertical = QBoxLayout.Direction.TopToBottom
        self.results_layout.setDirection(horizontal if event.size().width() >= 920 else vertical)
        self.charts_layout.setDirection(horizontal if event.size().width() >= 660 else vertical)

    def dropped_audio(self, mime):
        urls = mime.urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            path = Path(urls[0].toLocalFile())
            if path.suffix.lower() == ".mp3" and path.is_file():
                return path
        return None

    def dragEnterEvent(self, event):
        if not self.running and self.dropped_audio(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = self.dropped_audio(event.mimeData())
        if path and not self.running:
            self.set_file(path)
            event.acceptProposedAction()

    def set_player(self, player: Player | None):
        self.player = player
        self.generation += 1
        self.path = None
        self.plot_pending = False
        self.file_label.setText("尚未选择音频")
        self.file_label.setToolTip("")
        self.pending_seek = None
        self.media.stop()
        self.media.setSource(QUrl())
        self.peak_level.clear()
        self.heatmap.clear()
        self.frequency_tabs.button(1).setToolTip("幅度频谱")
        self.wave.clear()
        self.spectrum.clear()
        self.clear_result()
        self.refresh_models()
        self.mark_status("")
        self._sync()

    def refresh_models(self):
        choice = self.model_combo.currentData()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        try:
            model_ids = self.prediction.available_models()
        except (OSError, ValueError):
            model_ids = []
        for model in model_ids:
            self.model_combo.addItem(MODEL_NAMES.get(model, str(model)), model)
        if not model_ids:
            self.model_combo.addItem("暂无模型文件", None)
        index = self.model_combo.findData(choice)
        if index >= 0:
            self.model_combo.setCurrentIndex(index)
        self.model_combo.blockSignals(False)
        self._sync()

    def mark_status(self, message: str, *, failure=False):
        self.status.setObjectName("error" if failure else "status")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.status.setText(message)

    def _sync(self):
        self.choose_button.setEnabled(not self.running)
        self.model_combo.setEnabled(not self.running and self.model_combo.currentData() is not None)
        self.run_button.setEnabled(
            bool(self.player and self.path and self.model_combo.currentData())
            and not self.running and not self.plot_pending
        )
        self.run_button.setText("正在识别…" if self.running else "开始识别")
        self.play_button.setEnabled(self.path is not None)
        self.rate.setEnabled(self.path is not None)
        self.play_similar_button.setEnabled(select_row(self.retrieval, len(self.similar_results)) is not None)

    def clear_result(self):
        self.result_title.setText("等待识别")
        self.result_text.setText("识别完成后显示模型分数、游戏库存与弹量。")
        self.distance_value.setText("—")
        self.similar_results = []
        fill_table(self.retrieval, ())

    def choose(self):
        directories = (self.root / "原始音频文件", self.root / "data" / "raw", self.root)
        start = next(path for path in directories if path.is_dir())
        filename, _ = QFileDialog.getOpenFileName(self, "选择课程 MP3", str(start), "MP3 (*.mp3 *.MP3)")
        if filename:
            self.set_file(Path(filename))

    def set_file(self, path: Path):
        if self.running:
            return
        path = Path(path).resolve()
        if not path.is_file() or path.suffix.lower() != ".mp3":
            self.mark_status("请选择有效的 MP3 文件。", failure=True)
            return
        self.path = path
        self.generation += 1
        self.pending_seek = None
        self.media.stop()
        self.media.setSource(QUrl())
        self.file_label.setText(path.name)
        self.file_label.setToolTip(str(path))
        self.peak_level.clear()
        self.heatmap.clear()
        self.frequency_tabs.button(1).setToolTip("幅度频谱")
        self.wave.clear()
        self.spectrum.clear()
        self.clear_result()
        self.plot_pending = True
        self.mark_status("正在读取音频…")
        self._start(self.generation, lambda: load_plots(path), self._plot_loaded, self._plot_failed)
        self._sync()

    @Slot(object, object)
    def _plot_loaded(self, generation, values):
        if generation != self.generation:
            return
        self.plot_pending = False
        time, waveform, frequency, magnitude, levels, duration, sample_rate = values
        self.heatmap.set_data(levels, duration, sample_rate)
        self.wave.set_values(time, waveform)
        self.spectrum.set_values(frequency, magnitude)
        if self.wave.values is not None:
            self.peak_level.setText(f"峰值 {abs(self.wave.values[1]).max():.3f}")
        if self.spectrum.values is not None and self.wave.values is not None and self.wave.values[1].any():
            hz, db = self.spectrum.values
            self.frequency_tabs.button(1).setToolTip(f"幅度频谱 · 主峰 {hz[db.argmax()]:.0f} Hz")
        if not self.running:
            self.mark_status(f"音频已读取 · {time[-1]:.2f} 秒" if len(time) else "音频已读取")
        self._sync()

    @Slot(object, str)
    def _plot_failed(self, generation, reason):
        if generation != self.generation:
            return
        self.plot_pending = False
        if not self.running:
            self.mark_status(f"音频读取失败 · {reason}", failure=True)
        self._sync()

    def _start(self, key, operation, success, failure):
        worker = Task(key, operation)
        self.tasks.add(worker)
        worker.signals.success.connect(success)
        worker.signals.failure.connect(failure)
        worker.signals.finished.connect(self._task_done)
        self.pool.start(worker)

    @Slot(object)
    def _task_done(self, worker):
        self.tasks.discard(worker)

    def run(self):
        if self.running or self.plot_pending or self.player is None or self.path is None:
            return
        model = self.model_combo.currentData()
        if model is None:
            self.mark_status("没有可用模型。请检查 models/ 中的训练产物。", failure=True)
            return
        path, player = self.path, self.player
        self.running = True
        self.mark_status("正在识别、预测游戏内距离并检索相似样本…")
        self._sync()
        self._start(self.generation, lambda: self.pipeline.infer(player, path, str(model)),
                    self._prediction_done, self._prediction_failed)

    @Slot(object, object)
    def _prediction_done(self, generation, outcome):
        self.running = False
        if generation == self.generation:
            self.show_result(outcome.result, outcome.weapon, outcome.held)
            self.mark_status("识别完成 · 已保存到当前账号的历史")
        self.completed.emit()
        self._sync()

    @Slot(object, str)
    def _prediction_failed(self, generation, reason):
        self.running = False
        if generation == self.generation:
            self.mark_status(f"识别失败 · {reason}", failure=True)
        self._sync()

    def show_result(self, result, weapon, held):
        course_label = str(result["label"])
        title = weapon.name if weapon else ("无枪声" if course_label.casefold() == "nogun" else course_label)
        self.result_title.setText(title)
        score_text = ""
        if result.get("score") is not None:
            score_text = f"  ·  {result.get('score_type') or '模型分数'} {float(result['score']):.3f}"
        details = [f"课程类别 {course_label}{score_text}"]
        if weapon:
            details.append(f"类别 {weapon.category or '未提供'}  ·  伤害 {format_number(weapon.damage)}  ·  射速 {format_number(weapon.fire_rate)}")
            if held:
                details.append(f"当前玩家持有  ·  剩余弹量 {held.remaining}")
            else:
                details.append("当前玩家未持有")
        elif course_label.casefold() != "nogun":
            details.append("课程武器表暂无此标签的匹配项。")
        self.result_text.setText("\n".join(details))
        distance = result.get("distance")
        distance_text = "暂无距离输出" if distance is None else str(distance)
        if distance is not None and result.get("distance_score") is not None:
            distance_text += f"  ·  {result.get('distance_score_type') or '模型分数'} {float(result['distance_score']):.3f}"
        self.distance_value.setText(distance_text)
        self.similar_results = list(result.get("similar") or ())
        fill_table(self.retrieval, (
            (Path(item["path"]).name, item.get("label"), item.get("distance"), item.get("direction"), f"{item['similarity']:.3f}")
            for item in self.similar_results
        ))
        if self.similar_results:
            self.retrieval.selectRow(0)

    def toggle_play(self):
        if self.path is None:
            return
        url = QUrl.fromLocalFile(str(self.path))
        if self.media.source() == url and self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
        else:
            self.play(self.path)

    def play_similar(self):
        index = select_row(self.retrieval, len(self.similar_results))
        if index is not None:
            self.play(Path(self.similar_results[index]["path"]))

    def seek_original(self, seconds):
        if self.path is None or self.wave.values is None:
            return
        url = QUrl.fromLocalFile(str(self.path))
        self.pending_seek = (url, max(0, round(seconds * 1000)))
        if self.media.source() != url:
            self.media.setSource(url)
        self.media.play()
        self.finish_seek()

    def finish_seek(self, *_):
        if self.pending_seek is None or not self.media.isSeekable() or self.media.duration() <= 0:
            return
        if (self.media.playbackState() != QMediaPlayer.PlaybackState.PlayingState or
                self.media.mediaStatus() in (QMediaPlayer.MediaStatus.LoadingMedia, QMediaPlayer.MediaStatus.NoMedia)):
            return
        url, position = self.pending_seek
        if self.media.source() == url:
            self.pending_seek = None
            self.media.setPosition(min(position, max(0, self.media.duration() - 1)))

    def play(self, path):
        self.pending_seek = None
        path = path if path.is_absolute() else self.root / path
        if not path.is_file():
            self.mark_status("无法播放，此录音未复制到当前展示目录。", failure=True)
            return
        url = QUrl.fromLocalFile(str(path))
        if self.media.source() != url:
            self.media.setSource(url)
        self.media.play()

    def sync_cursor(self, *_):
        original = self.path and self.media.source() == QUrl.fromLocalFile(str(self.path))
        active = self.media.playbackState() != QMediaPlayer.PlaybackState.StoppedState
        seconds = self.media.position() / 1000 if original and active else None
        self.wave.set_play_seconds(seconds)
        self.heatmap.set_play_seconds(seconds)

    def _sync_play(self, state):
        self.sync_cursor()
        original = self.path and self.media.source() == QUrl.fromLocalFile(str(self.path))
        self.play_button.setText("暂停" if original and state == QMediaPlayer.PlaybackState.PlayingState else "播放")

    def _play_error(self, _error, reason):
        self.pending_seek = None
        self.mark_status(f"播放失败 · {reason}", failure=True)
