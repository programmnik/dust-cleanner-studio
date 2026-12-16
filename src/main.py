import sys
from pathlib import Path
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QTextEdit, QFileDialog,
    QListWidget, QProgressBar, QSpinBox, QDoubleSpinBox,
    QCheckBox, QTabWidget, QFormLayout, QGroupBox, QMessageBox
)
from PySide6.QtCore import Qt, QSettings
from worker import BatchWorker


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DustCleaner Studio — Авто-ретушь и видеоотчеты")
        self.resize(900, 650)
        self.settings = QSettings("DustCleaner", "StudioApp")

        self.selected_files: list[Path] = []
        self.worker: BatchWorker | None = None

        self._init_ui()
        self._load_settings()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        # === ВКЛАДКА 1: ОБРАБОТКА ===
        work_tab = QWidget()
        work_layout = QVBoxLayout(work_tab)

        # Кнопки выбора файлов
        btn_row = QHBoxLayout()
        self.btn_add_files = QPushButton("Выбрать файлы (Ctrl + клик)...")
        self.btn_add_folder = QPushButton("Выбрать всю папку...")
        self.btn_clear = QPushButton("Очистить список")

        self.btn_add_files.clicked.connect(self.select_files)
        self.btn_add_folder.clicked.connect(self.select_folder)
        self.btn_clear.clicked.connect(self.clear_files)

        btn_row.addWidget(self.btn_add_files)
        btn_row.addWidget(self.btn_add_folder)
        btn_row.addWidget(self.btn_clear)
        work_layout.addLayout(btn_row)

        # Список выбранных фото
        self.file_list_widget = QListWidget()
        work_layout.addWidget(QLabel("Очередь изображений:"))
        work_layout.addWidget(self.file_list_widget)

        # Папка сохранения
        out_row = QHBoxLayout()
        self.out_dir_edit = QLineEdit()
        self.out_dir_edit.setPlaceholderText("Папка для сохранения (по умолчанию: ./output рядом с исходниками)")
        btn_browse_out = QPushButton("Обзор...")
        btn_browse_out.clicked.connect(self.select_output_dir)
        out_row.addWidget(QLabel("Сохранить в:"))
        out_row.addWidget(self.out_dir_edit)
        out_row.addWidget(btn_browse_out)
        work_layout.addLayout(out_row)

        # Блок управления видеоотчетами
        video_group = QGroupBox("Настройка видеоотчетов (человечная имитация кисти)")
        video_layout = QVBoxLayout(video_group)

        self.chk_video_all = QCheckBox("Записывать видеоотчет для ВСЕХ выбранных изображений")
        self.chk_video_all.toggled.connect(self._toggle_video_names_input)
        video_layout.addWidget(self.chk_video_all)

        video_layout.addWidget(QLabel("Или укажите имена файлов для видеоотчета (через запятую или с новой строки, можно без расширения):"))
        self.video_names_edit = QTextEdit()
        self.video_names_edit.setMaximumHeight(70)
        self.video_names_edit.setPlaceholderText("Например: IMG_0042.jpg, mouse_top_05, photo_19")
        video_layout.addWidget(self.video_names_edit)

        work_layout.addWidget(video_group)

        # Прогресс и запуск
        self.progress_bar = QProgressBar()
        work_layout.addWidget(self.progress_bar)

        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setMaximumHeight(120)
        work_layout.addWidget(self.log_output)

        action_row = QHBoxLayout()
        self.btn_start = QPushButton("▶ Запустить обработку")
        self.btn_start.setStyleSheet("font-weight: bold; padding: 8px;")
        self.btn_stop = QPushButton("⏹ Остановить")
        self.btn_stop.setEnabled(False)

        self.btn_start.clicked.connect(self.start_processing)
        self.btn_stop.clicked.connect(self.stop_processing)

        action_row.addWidget(self.btn_start)
        action_row.addWidget(self.btn_stop)
        work_layout.addLayout(action_row)

        self.tabs.addTab(work_tab, "Обработка")

        # === ВКЛАДКА 2: НАСТРОЙКИ ===
        settings_tab = QWidget()
        settings_layout = QFormLayout(settings_tab)

        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, 8)
        self.spin_workers.setValue(4)
        self.spin_workers.setToolTip("Максимум 8 параллельных процессов для рендера видео")

        self.spin_gamma = QDoubleSpinBox()
        self.spin_gamma.setRange(0.05, 3.0)
        self.spin_gamma.setSingleStep(0.05)
        self.spin_gamma.setValue(0.25)
        self.spin_gamma.setToolTip("Значение < 1.0 затемняет светлый фон и проявляет темные пылинки")

        self.spin_padding = QSpinBox()
        self.spin_padding.setRange(10, 150)
        self.spin_padding.setValue(35)
        self.spin_padding.setSuffix(" px")
        self.spin_padding.setToolTip("Запас вокруг мыши и её тени, куда кисть не зайдет")

        btn_save_settings = QPushButton("Сохранить настройки")
        btn_save_settings.clicked.connect(self._save_settings)

        settings_layout.addRow("Параллельные процессы (1–8):", self.spin_workers)
        settings_layout.addRow("Гамма поиска соринок:", self.spin_gamma)
        settings_layout.addRow("Защитный отступ вокруг мыши/тени:", self.spin_padding)
        settings_layout.addRow("", btn_save_settings)

        self.tabs.addTab(settings_tab, "Настройки")

    def _toggle_video_names_input(self, checked: bool):
        self.video_names_edit.setEnabled(not checked)

    def _load_settings(self):
        self.spin_workers.setValue(int(self.settings.value("workers", 4)))
        self.spin_gamma.setValue(float(self.settings.value("gamma", 0.25)))
        self.spin_padding.setValue(int(self.settings.value("padding", 35)))

    def _save_settings(self):
        self.settings.setValue("workers", self.spin_workers.value())
        self.settings.setValue("gamma", self.spin_gamma.value())
        self.settings.setValue("padding", self.spin_padding.value())
        QMessageBox.information(self, "Настройки", "Параметры успешно сохранены.")

    def select_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите одно или несколько изображений",
            "",
            "Изображения (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)"
        )
        if files:
            self._add_paths([Path(f) for f in files])

    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку с фотографиями")
        if folder:
            p = Path(folder)
            imgs = sorted([f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS])
            self._add_paths(imgs)

    def _add_paths(self, paths: list[Path]):
        existing = set(self.selected_files)
        for p in paths:
            if p not in existing:
                self.selected_files.append(p)
                self.file_list_widget.addItem(str(p))
        self.log_output.append(f"Всего в очереди: {len(self.selected_files)} шт.")

    def clear_files(self):
        self.selected_files.clear()
        self.file_list_widget.clear()
        self.progress_bar.setValue(0)

    def select_output_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для сохранения результатов")
        if folder:
            self.out_dir_edit.setText(folder)

    def _parse_video_targets(self) -> set[str]:
        raw = self.video_names_edit.toPlainText()
        tokens = raw.replace("\n", ",").split(",")
        return {t.strip().lower() for t in tokens if t.strip()}

    def start_processing(self):
        if not self.selected_files:
            QMessageBox.warning(self, "Внимание", "Сначала выберите файлы или папку.")
            return

        custom_out = self.out_dir_edit.text().strip()
        video_all = self.chk_video_all.isChecked()
        target_names = self._parse_video_targets()

        tasks = []
        for fpath in self.selected_files:
            out_dir = Path(custom_out) if custom_out else (fpath.parent / "output")
            out_dir.mkdir(parents=True, exist_ok=True)

            # Проверяем, нужно ли писать видео для этого файла (по имени с расширением или без)
            need_video = video_all or (fpath.name.lower() in target_names) or (fpath.stem.lower() in target_names)

            tasks.append({
                "input_path": str(fpath),
                "output_dir": str(out_dir),
                "record_video": need_video,
                "gamma": self.spin_gamma.value(),
                "padding": self.spin_padding.value(),
            })

        self.progress_bar.setMaximum(len(tasks))
        self.progress_bar.setValue(0)
        self.log_output.clear()
        self.log_output.append(f"Старт обработки ({self.spin_workers.value()} процессов)...")

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

        self.worker = BatchWorker(tasks, max_workers=self.spin_workers.value())
        self.worker.progress_updated.connect(self._on_progress)
        self.worker.finished_all.connect(self._on_finished)
        self.worker.start()

    def stop_processing(self):
        if self.worker:
            self.worker.cancel()
            self.log_output.append("Остановка процессов...")
            self.btn_stop.setEnabled(False)

    def _on_progress(self, current: int, total: int, msg: str):
        self.progress_bar.setValue(current)
        self.log_output.append(msg)

    def _on_finished(self):
        self.log_output.append("=== Готово! ===")
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
