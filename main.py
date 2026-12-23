import sys, os, json, time, threading, subprocess
from pathlib import Path
import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QListWidget, QListWidgetItem, QFileDialog, QComboBox,
    QSlider, QMessageBox, QInputDialog, QCheckBox, QFrame, QLineEdit
)

APP_NAME = "4ymazis sound"
TARGET_SR = 48000
CONFIG_DIR = Path(os.getenv("APPDATA", str(Path.home()))) / APP_NAME
CONFIG_FILE = CONFIG_DIR / "settings.json"
STARTUP_DIR = Path(os.getenv("APPDATA", str(Path.home()))) / r"Microsoft\Windows\Start Menu\Programs\Startup"
STARTUP_FILE = STARTUP_DIR / "4ymazis-sound-start.bat"

def load_config():
    try:
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"sounds": [], "cable_device": "", "monitor_device": "", "monitor": True, "autostart": False, "volume": 80, "theme": "Фиолетовая"}

def save_config(cfg):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

class AudioEngine:
    """Buffered mixer with an independent sample cursor for each output route."""
    def __init__(self):
        self.lock = threading.RLock()
        self.clips = []
        self.volume = 0.8
        self.streams = {}

    def add_clip(self, path):
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if sr != TARGET_SR:
            from math import gcd
            g = gcd(TARGET_SR, sr)
            data = resample_poly(data, TARGET_SR // g, sr // g, axis=0).astype(np.float32)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2:
            data = data[:, :2]
        return np.ascontiguousarray(data, dtype=np.float32)

    def play(self, data):
        with self.lock:
            routes = tuple(self.streams.keys())
            self.clips.append({"data": data, "positions": {route: 0 for route in routes}})

    def stop(self):
        with self.lock:
            self.clips.clear()

    def callback(self, outdata, frames, time_info, status, route):
        # Do not use wall-clock time to calculate the read position: callback
        # scheduling jitter otherwise skips/repeats samples and sounds like crackle.
        outdata.fill(0)
        with self.lock:
            vol = self.volume
            for clip in self.clips:
                data = clip["data"]
                positions = clip["positions"]
                pos = positions.setdefault(route, 0)
                if pos >= len(data):
                    continue
                count = min(frames, len(data) - pos)
                if count:
                    outdata[:count] += data[pos:pos + count]
                    positions[route] = pos + count

            active_routes = set(self.streams.keys())
            kept = []
            for clip in self.clips:
                positions = clip["positions"]
                # Remove cursors for routes that have been closed.
                for old_route in tuple(positions):
                    if old_route not in active_routes:
                        del positions[old_route]
                if not positions or any(positions.get(r, 0) < len(clip["data"]) for r in active_routes):
                    kept.append(clip)
            self.clips = kept

        if vol != 1.0:
            outdata *= vol
        np.clip(outdata, -0.98, 0.98, out=outdata)

    def open_route(self, route, device):
        self.close_route(route)
        if device is None:
            return
        stream = sd.OutputStream(
            device=device,
            samplerate=TARGET_SR,
            channels=2,
            dtype="float32",
            blocksize=1024,
            latency="high",
            callback=lambda out, frames, ti, st: self.callback(out, frames, ti, st, route)
        )
        stream.start()
        self.streams[route] = stream
        with self.lock:
            for clip in self.clips:
                clip["positions"][route] = 0

    def close_route(self, route):
        stream = self.streams.pop(route, None)
        with self.lock:
            for clip in self.clips:
                clip["positions"].pop(route, None)
        if stream:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def close(self):
        for route in list(self.streams):
            self.close_route(route)

class SoundWave(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("4ymazis sound — Soundboard")
        self.resize(1040, 700)
        self.cfg = load_config()
        self.engine = AudioEngine()
        self.paths = []
        self.hotkeys = self.cfg.get("hotkeys", {})
        self.build_ui()
        self.refresh_devices()
        self.load_sounds()
        self.apply_audio_routes()
        self.set_volume(self.cfg.get("volume", 80))
        self.monitor_check.setChecked(self.cfg.get("monitor", True))
        self.autostart_check.setChecked(self.cfg.get("autostart", False))
        self.register_hotkeys()
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #10131b; color: #e8ecf5; font-family: Segoe UI; font-size: 10pt; }
            QLabel#title { font-size: 23pt; font-weight: 700; color: #f4f6ff; }
            QLabel#muted { color: #929bb0; }
            QFrame#panel { background: #191e2a; border: 1px solid #293143; border-radius: 14px; }
            QPushButton { background: #293348; border: 1px solid #39465f; border-radius: 9px; padding: 10px 15px; }
            QPushButton:hover { background: #35435d; }
            QPushButton#primary { background: #6d5dfc; border: 0; font-weight: 700; }
            QPushButton#danger { background: #a83e55; border: 0; }
            QListWidget, QComboBox, QLineEdit { background: #111722; border: 1px solid #303b50; border-radius: 8px; padding: 8px; }
            QListWidget::item { padding: 12px; border-bottom: 1px solid #252d3c; }
            QListWidget::item:selected { background: #34305f; border-radius: 6px; }
            QComboBox QAbstractItemView { background: #191e2a; selection-background-color: #5146b8; }
            QSlider::groove:horizontal { height: 6px; background: #30394b; border-radius: 3px; }
            QSlider::handle:horizontal { background: #8c80ff; width: 16px; margin: -5px 0; border-radius: 8px; }
            QCheckBox { spacing: 9px; }
        """)
        saved_theme = self.cfg.get("theme", "Фиолетовая")
        self.theme_combo.setCurrentText(saved_theme)
        self.apply_theme(saved_theme)
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self.update_status)
        self.status_timer.start(1500)

    def change_theme(self, theme):
        self.cfg["theme"] = theme
        self.apply_theme(theme)
        self.save_settings()

    def apply_theme(self, theme):
        accents = {
            "Розовая": ("#e84f9b", "#f06db0", "#4d2942", "#392034"),
            "Фиолетовая": ("#6d5dfc", "#8c80ff", "#34305f", "#5146b8"),
            "Жёлтая": ("#d5a928", "#f0c84b", "#514321", "#786020"),
        }
        accent, hover, selected, active = accents.get(theme, accents["Фиолетовая"])
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{ background: #10131b; color: #e8ecf5; font-family: Segoe UI; font-size: 10pt; }}
            QLabel#title {{ font-size: 23pt; font-weight: 700; color: #f4f6ff; }}
            QLabel#muted {{ color: #929bb0; }}
            QFrame#panel {{ background: #191e2a; border: 1px solid #293143; border-radius: 14px; }}
            QPushButton {{ background: #293348; border: 1px solid #39465f; border-radius: 9px; padding: 10px 15px; }}
            QPushButton:hover {{ background: #35435d; }}
            QPushButton#primary {{ background: {accent}; border: 0; font-weight: 700; }}
            QPushButton#primary:hover {{ background: {hover}; }}
            QPushButton#danger {{ background: #a83e55; border: 0; }}
            QListWidget, QComboBox, QLineEdit {{ background: #111722; border: 1px solid #303b50; border-radius: 8px; padding: 8px; }}
            QListWidget::item {{ padding: 12px; border-bottom: 1px solid #252d3c; }}
            QListWidget::item:selected {{ background: {selected}; border-radius: 6px; }}
            QComboBox QAbstractItemView {{ background: #191e2a; selection-background-color: {active}; }}
            QSlider::groove:horizontal {{ height: 6px; background: #30394b; border-radius: 3px; }}
            QSlider::handle:horizontal {{ background: {hover}; width: 16px; margin: -5px 0; border-radius: 8px; }}
            QCheckBox {{ spacing: 9px; }}
        """)

    def panel(self, layout):
        frame = QFrame()
        frame.setObjectName("panel")
        frame.setLayout(layout)
        return frame

    def build_ui(self):
        root = QWidget()
        main = QVBoxLayout(root)
        main.setContentsMargins(26, 22, 26, 22)
        main.setSpacing(16)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("4ymazis sound")
        title.setObjectName("title")
        subtitle = QLabel("Твоя музыка и звуки — прямо в голосовой чат")
        subtitle.setObjectName("muted")
        titles.addWidget(title); titles.addWidget(subtitle)
        header.addLayout(titles); header.addStretch()
        self.status_label = QLabel("● Аудио не настроено")
        self.status_label.setObjectName("muted")
        header.addWidget(self.status_label)
        main.addLayout(header)

        content = QHBoxLayout()
        left = QVBoxLayout()
        lib_head = QHBoxLayout()
        lib_head.addWidget(QLabel("Звуковая библиотека"))
        lib_head.addStretch()
        add_btn = QPushButton("＋ Добавить файлы")
        add_btn.setObjectName("primary")
        add_btn.clicked.connect(self.add_files)
        lib_head.addWidget(add_btn)
        left.addLayout(lib_head)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск по названию…")
        self.search.textChanged.connect(self.filter_sounds)
        left.addWidget(self.search)
        self.sound_list = QListWidget()
        self.sound_list.itemDoubleClicked.connect(self.play_selected)
        left.addWidget(self.sound_list, 1)
        actions = QHBoxLayout()
        play_btn = QPushButton("▶  Воспроизвести")
        play_btn.setObjectName("primary")
        play_btn.clicked.connect(self.play_selected)
        stop_btn = QPushButton("■  Стоп всё")
        stop_btn.setObjectName("danger")
        stop_btn.clicked.connect(self.stop_all)
        remove_btn = QPushButton("Удалить")
        remove_btn.clicked.connect(self.remove_selected)
        actions.addWidget(play_btn); actions.addWidget(stop_btn); actions.addWidget(remove_btn)
        left.addLayout(actions)
        content.addWidget(self.panel(left), 3)

        right = QVBoxLayout()
        right.addWidget(QLabel("ОФОРМЛЕНИЕ"))
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["Розовая", "Фиолетовая", "Жёлтая"])
        self.theme_combo.currentTextChanged.connect(self.change_theme)
        right.addWidget(self.theme_combo)
        right.addSpacing(8)
        right.addWidget(QLabel("ВЫВОД ЗВУКА"))
        right.addWidget(QLabel("Виртуальный кабель (выбери CABLE Input)"))
        self.cable_combo = QComboBox()
        right.addWidget(self.cable_combo)
        right.addWidget(QLabel("Наушники — чтобы слышать звук самому"))
        self.monitor_combo = QComboBox()
        right.addWidget(self.monitor_combo)
        self.monitor_check = QCheckBox("Дублировать звук в наушники")
        self.monitor_check.stateChanged.connect(self.toggle_monitor)
        right.addWidget(self.monitor_check)
        right.addSpacing(8)
        right.addWidget(QLabel("Громкость"))
        self.volume_label = QLabel("80%")
        right.addWidget(self.volume_label)
        self.volume_slider = QSlider(Qt.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.valueChanged.connect(self.set_volume)
        right.addWidget(self.volume_slider)
        right.addSpacing(14)
        right.addWidget(QLabel("ГОРЯЧИЕ КЛАВИШИ"))
        hotkey_info = QLabel("Выбери звук в списке и нажми «Назначить клавишу». Горячие клавиши работают глобально.")
        hotkey_info.setWordWrap(True); hotkey_info.setObjectName("muted")
        right.addWidget(hotkey_info)
        assign = QPushButton("⌨  Назначить клавишу")
        assign.clicked.connect(self.assign_hotkey)
        right.addWidget(assign)
        self.hotkey_label = QLabel("Назначения появятся здесь")
        self.hotkey_label.setWordWrap(True); self.hotkey_label.setObjectName("muted")
        right.addWidget(self.hotkey_label)
        right.addSpacing(12)
        right.addWidget(QLabel("ЗАПУСК"))
        self.autostart_check = QCheckBox("Запускать вместе с Windows")
        self.autostart_check.stateChanged.connect(self.toggle_autostart)
        right.addWidget(self.autostart_check)
        right.addStretch()
        refresh = QPushButton("↻ Обновить аудиоустройства")
        refresh.clicked.connect(self.refresh_devices)
        right.addWidget(refresh)
        note = QLabel("Для Discord выбери микрофон «CABLE Output». В игре укажи то же устройство ввода.")
        note.setWordWrap(True); note.setObjectName("muted")
        right.addWidget(note)
        content.addWidget(self.panel(right), 2)
        main.addLayout(content, 1)
        self.setCentralWidget(root)

    def refresh_devices(self):
        try:
            devices = sd.query_devices()
            outputs = [(i, d["name"]) for i, d in enumerate(devices) if d["max_output_channels"] >= 2]
            self.cable_combo.clear(); self.monitor_combo.clear()
            self.cable_combo.addItem("— Выбери устройство —", None)
            self.monitor_combo.addItem("— Не использовать —", None)
            for i, name in outputs:
                self.cable_combo.addItem(name, i)
                self.monitor_combo.addItem(name, i)
            self.select_combo_text(self.cable_combo, self.cfg.get("cable_device", ""))
            self.select_combo_text(self.monitor_combo, self.cfg.get("monitor_device", ""))
            self.cable_combo.currentIndexChanged.connect(self.routes_changed)
            self.monitor_combo.currentIndexChanged.connect(self.routes_changed)
        except Exception as e:
            QMessageBox.warning(self, "Аудио", f"Не удалось получить список устройств:\n{e}")

    def select_combo_text(self, combo, text):
        if text:
            idx = combo.findText(text)
            if idx >= 0: combo.setCurrentIndex(idx)

    def routes_changed(self, *_):
        self.apply_audio_routes()
        self.save_settings()

    def apply_audio_routes(self):
        for route in ("cable", "monitor"):
            self.engine.close_route(route)
        cable = self.cable_combo.currentData()
        monitor = self.monitor_combo.currentData() if self.monitor_check.isChecked() else None
        try:
            if cable is not None: self.engine.open_route("cable", cable)
            if monitor is not None and monitor != cable: self.engine.open_route("monitor", monitor)
            elif monitor is not None and monitor == cable:
                self.status_label.setText("● Наушники и кабель совпадают")
        except Exception as e:
            QMessageBox.warning(self, "Не удалось открыть аудиовыход", str(e))
        self.update_status()

    def update_status(self):
        cable = self.cable_combo.currentData()
        if cable is not None and "cable" in self.engine.streams:
            self.status_label.setText("● Передача звука активна")
            self.status_label.setStyleSheet("color:#55d6a5")
        else:
            self.status_label.setText("● Выбери виртуальный кабель")
            self.status_label.setStyleSheet("color:#e4b45c")

    def load_sounds(self):
        self.paths = [p for p in self.cfg.get("sounds", []) if os.path.isfile(p)]
        self.render_sounds()

    def render_sounds(self):
        self.sound_list.clear()
        for path in self.paths:
            name = Path(path).name
            hotkey = next((k for k, v in self.hotkeys.items() if v == path), "")
            item = QListWidgetItem(("⌨ " + hotkey + "     " if hotkey else "♪     ") + name)
            item.setData(Qt.UserRole, path)
            self.sound_list.addItem(item)
        self.filter_sounds(self.search.text() if hasattr(self, "search") else "")

    def filter_sounds(self, text):
        for i in range(self.sound_list.count()):
            item = self.sound_list.item(i)
            item.setHidden(text.lower() not in Path(item.data(Qt.UserRole)).name.lower())

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Добавить аудиофайлы", "", "Аудио (*.mp3 *.wav *.ogg *.flac *.aiff);;Все файлы (*.*)")
        added = 0
        for path in paths:
            if path not in self.paths:
                try:
                    self.engine.add_clip(path)
                    self.paths.append(path); added += 1
                except Exception as e:
                    QMessageBox.warning(self, "Файл не загружен", f"{Path(path).name}\n{e}")
        self.render_sounds(); self.save_settings()

    def selected_path(self):
        item = self.sound_list.currentItem()
        return item.data(Qt.UserRole) if item else None

    def play_path(self, path):
        if not path: return
        try:
            self.engine.play(self.engine.add_clip(path))
        except Exception as e:
            QMessageBox.warning(self, "Ошибка воспроизведения", str(e))

    def play_selected(self, *_):
        self.play_path(self.selected_path())

    def stop_all(self):
        self.engine.stop()

    def remove_selected(self):
        path = self.selected_path()
        if path and path in self.paths:
            self.paths.remove(path)
            self.hotkeys.pop(path, None)
            self.render_sounds(); self.save_settings(); self.register_hotkeys()

    def assign_hotkey(self):
        path = self.selected_path()
        if not path:
            QMessageBox.information(self, "Горячая клавиша", "Сначала выбери звук в списке.")
            return
        key, ok = QInputDialog.getText(self, "Назначить клавишу", "Введи сочетание, например ctrl+alt+1 или F8:")
        if ok and key.strip():
            key = key.strip().lower()
            self.hotkeys[key] = path
            self.cfg["hotkeys"] = self.hotkeys
            self.register_hotkeys(); self.render_sounds(); self.save_settings()

    def register_hotkeys(self):
        try:
            import keyboard
            keyboard.unhook_all()
            self.hotkeys = self.cfg.get("hotkeys", {})
            for key, path in self.hotkeys.items():
                if path in self.paths:
                    keyboard.add_hotkey(key, lambda p=path: self.play_path(p), suppress=False)
            lines = [f"{Path(p).name}: {k}" for k, p in self.hotkeys.items() if p in self.paths]
            self.hotkey_label.setText("\n".join(lines) if lines else "Горячие клавиши не назначены")
        except Exception as e:
            self.hotkey_label.setText(f"Горячие клавиши недоступны: {e}")

    def set_volume(self, value):
        self.engine.volume = value / 100.0
        self.volume_label.setText(f"{value}%")
        self.cfg["volume"] = value
        self.save_settings()

    def toggle_monitor(self, *_):
        self.apply_audio_routes(); self.save_settings()

    def toggle_autostart(self, state):
        enabled = state == Qt.Checked
        try:
            STARTUP_DIR.mkdir(parents=True, exist_ok=True)
            if enabled:
                if getattr(sys, "frozen", False):
                    command = f'"{sys.executable}"'
                else:
                    py = Path(sys.executable).with_name("pythonw.exe")
                    command = f'"{py}" "{Path(__file__).resolve()}"'
                STARTUP_FILE.write_text("@echo off\r\nstart \"\" " + command + "\r\n", encoding="utf-8")
            elif STARTUP_FILE.exists():
                STARTUP_FILE.unlink()
            self.cfg["autostart"] = enabled
            self.save_settings()
        except Exception as e:
            QMessageBox.warning(self, "Автозапуск", str(e))

    def save_settings(self):
        self.cfg["sounds"] = self.paths
        self.cfg["cable_device"] = self.cable_combo.currentText() if self.cable_combo.currentData() is not None else ""
        self.cfg["monitor_device"] = self.monitor_combo.currentText() if self.monitor_combo.currentData() is not None else ""
        self.cfg["monitor"] = self.monitor_check.isChecked()
        self.cfg["theme"] = self.theme_combo.currentText() if hasattr(self, "theme_combo") else self.cfg.get("theme", "Фиолетовая")
        self.cfg["hotkeys"] = self.hotkeys
        save_config(self.cfg)

    def closeEvent(self, event):
        self.save_settings()
        self.engine.close()
        try:
            import keyboard
            keyboard.unhook_all()
        except Exception: pass
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    window = SoundWave()
    window.show()
    sys.exit(app.exec())
