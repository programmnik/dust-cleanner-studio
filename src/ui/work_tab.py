from pathlib import Path
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QLineEdit, QTextEdit, QFileDialog, QListWidget,
    QProgressBar, QCheckBox, QGroupBox
)
from PySide6.QtCore import Signal

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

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

        btn_row = QHBoxLayout()
        btn_files = QPushButton("Выбрать файлы (Ctrl + клик)...")
        btn_folder = QPushButton("Выбрать всю папку...")
        btn_clear = QPushButton("Очистить список")

        btn_files.clicked.connect(self.select_files)
        btn_folder.clicked.connect(self.select_folder)
        btn_clear.clicked.connect(self.clear_files)

        btn_row.addWidget(btn_files)
        btn_row.addWidget(btn_folder)
        btn_row.addWidget(btn_clear)
        layout.addLayout(btn_row)

        self.file_list = QListWidget()
        layout.addWidget(QLabel("Очередь изображений:"))
        layout.addWidget(self.file_list)

        out_row = QHBoxLayout()
        self.out_dir_edit = QLineEdit()
        self.out_dir_edit.setPlaceholderText("Папка сохранения (по умолчанию: ./output рядом с исходниками)")
        btn_out = QPushButton("Обзор...")
        btn_out.clicked.connect(self.select_output_dir)
        out_row.addWidget(QLabel("Сохранить в:"))
        out_row.addWidget(self.out_dir_edit)
        out_row.addWidget(btn_out)
        layout.addLayout(out_row)

        video_group = QGroupBox("Режимы работы и видеоотчеты")
        video_layout = QVBoxLayout(video_group)

        self.chk_mask_preview = QCheckBox("Диагностика: только показать маску мыши (50% чёрный) и метки детектора")
        self.chk_mask_preview.setStyleSheet("color: #2e7d32; font-weight: bold;")
        video_layout.addWidget(self.chk_mask_preview)

        self.chk_video_all = QCheckBox("Записывать видеоотчет для ВСЕХ выбранных изображений")
        self.chk_video_all.toggled.connect(lambda c: self.video_names_edit.setEnabled(not c))
        video_layout.addWidget(self.chk_video_all)

        video_layout.addWidget(QLabel("Или укажите имена файлов для видеоотчета (через запятую или с новой строки):"))
        self.video_names_edit = QTextEdit()
        self.video_names_edit.setMaximumHeight(65)
        self.video_names_edit.setPlaceholderText("Например: IMG_0042.jpg, mouse_top_05, photo_19")
        video_layout.addWidget(self.video_names_edit)
        layout.addWidget(video_group)

        self.progress_bar = QProgressBar()
        layout.addWidget(self.progress_bar)

        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setMaximumHeight(130)
        layout.addWidget(self.log_output)

        action_row = QHBoxLayout()
        self.btn_start = QPushButton("▶ Запустить обработку")
        self.btn_start.setStyleSheet("font-weight: bold; padding: 8px;")
        self.btn_stop = QPushButton("⏹ Остановить")
        self.btn_kill_srv = QPushButton("🔌 Выключить сервер ПК")
        self.btn_kill_srv.setStyleSheet("color: #c62828;")
        self.btn_kill_srv.clicked.connect(self.shutdown_server_requested.emit)
        self.btn_stop.setEnabled(False)

        self.btn_start.clicked.connect(self.start_requested.emit)
        self.btn_stop.clicked.connect(self.stop_requested.emit)

        action_row.addWidget(self.btn_start)
        action_row.addWidget(self.btn_stop)
        action_row.addWidget(self.btn_kill_srv)
        layout.addLayout(action_row)

    def select_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Выберите изображения", "",
            "Изображения (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)"
        )
        if files:
            self._add_paths([Path(f) for f in files])

    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку с фотографиями")
        if folder:
            imgs = sorted([f for f in Path(folder).iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS])
            self._add_paths(imgs)

    def _add_paths(self, paths: list[Path]):
        existing = set(self.selected_files)
        for p in paths:
            if p not in existing:
                self.selected_files.append(p)
                self.file_list.addItem(str(p))
        self.log_output.append(f"Всего в очереди: {len(self.selected_files)} шт.")

    def clear_files(self):
        self.selected_files.clear()
        self.file_list.clear()
        self.progress_bar.setValue(0)

    def select_output_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для сохранения результатов")
        if folder:
            self.out_dir_edit.setText(folder)

    def get_video_targets(self) -> tuple[bool, set[str]]:
        raw = self.video_names_edit.toPlainText()
        tokens = raw.replace("\n", ",").split(",")
        names = {t.strip().lower() for t in tokens if t.strip()}
        return self.chk_video_all.isChecked(), names

    def set_running_state(self, running: bool):
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
