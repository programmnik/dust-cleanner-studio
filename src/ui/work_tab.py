from pathlib import Path
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QListWidget,
    QLabel, QFileDialog, QGroupBox, QCheckBox, QTextEdit, QProgressBar, QLineEdit
)
from PySide6.QtCore import Qt, Signal

class WorkTab(QWidget):
    start_requested = Signal()
    stop_requested = Signal()
    shutdown_server_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.selected_files: list[Path] = []
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        top_btns = QHBoxLayout()
        for text, slot in [("Выбрать файлы...", self._select_files), ("Выбрать папку...", self._select_folder), ("Очистить", self._clear_files)]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            top_btns.addWidget(b)
        layout.addLayout(top_btns)

        self.file_list = QListWidget()
        self.file_list.setMaximumHeight(120)
        layout.addWidget(self.file_list)

        out_row = QHBoxLayout()
        self.out_dir_edit = QLineEdit()
        self.out_dir_edit.setPlaceholderText("По умолчанию: папка 'output' рядом с фото")
        btn_out = QPushButton("Обзор...")
        btn_out.clicked.connect(self._select_out_dir)
        out_row.addWidget(QLabel("Сохранить в:"))
        out_row.addWidget(self.out_dir_edit)
        out_row.addWidget(btn_out)
        layout.addLayout(out_row)

        grp = QGroupBox("Режимы работы, видео и логирование")
        v_lay = QVBoxLayout(grp)
        self.chk_mask_preview = QCheckBox("Диагностика: только показать маску мыши (50% чёрный) и метки детектора")
        self.chk_mask_preview.setStyleSheet("color: #2e7d32; font-weight: bold;")
        self.chk_video_all = QCheckBox("Записывать видеоотчет для ВСЕХ выбранных изображений")
        self.chk_save_logs = QCheckBox("Сохранять дебаг-логи (*.txt)")
        self.video_names_edit = QTextEdit()
        self.video_names_edit.setMaximumHeight(45)
        self.video_names_edit.setPlaceholderText("Имена файлов для видеоотчёта (через запятую)...")
        self.chk_video_all.toggled.connect(lambda c: self.video_names_edit.setEnabled(not c))
        for w in (self.chk_mask_preview, self.chk_video_all, self.chk_save_logs, self.video_names_edit):
            v_lay.addWidget(w)
        layout.addWidget(grp)

        self.progress_bar = QProgressBar()
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.log_box)

        act = QHBoxLayout()
        self.btn_start = QPushButton("▶ Запустить обработку")
        self.btn_start.clicked.connect(self.start_requested.emit)
        self.btn_stop = QPushButton("⏹ Остановить")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_requested.emit)
        self.btn_kill = QPushButton("🔌 Выключить сервер ПК")
        self.btn_kill.setStyleSheet("color: #c62828;")
        self.btn_kill.clicked.connect(self.shutdown_server_requested.emit)
        for b in (self.btn_start, self.btn_stop, self.btn_kill):
            act.addWidget(b)
        layout.addLayout(act)

    def _select_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Выберите фото", "", "Images (*.png *.jpg *.jpeg *.webp)")
        self._add_paths([Path(f) for f in files])

    def _select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку")
        if folder:
            exts = {".png", ".jpg", ".jpeg", ".webp"}
            self._add_paths(sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in exts))

    def _add_paths(self, paths: list[Path]):
        existing = set(self.selected_files)
        for p in paths:
            if p not in existing:
                self.selected_files.append(p)
                self.file_list.addItem(str(p))

    def _clear_files(self):
        self.selected_files.clear()
        self.file_list.clear()

    def _select_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Папка вывода")
        if d:
            self.out_dir_edit.setText(d)

    def get_video_targets(self) -> tuple[bool, set[str]]:
        raw = self.video_names_edit.toPlainText().replace("\n", ",")
        return self.chk_video_all.isChecked(), {x.strip().lower() for x in raw.split(",") if x.strip()}

    def set_running_state(self, running: bool):
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)

    def append_log(self, text: str):
        self.log_box.append(text)
