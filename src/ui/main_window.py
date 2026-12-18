from pathlib import Path
from PySide6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QTabWidget, QMessageBox
from PySide6.QtCore import QSettings
from worker import BatchWorker
from resources import calculate_optimal_workers
from .work_tab import WorkTab
from .settings_tab import SettingsTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DustCleaner Studio — Авто-ретушь и видеоотчеты")
        self.resize(900, 650)
        self.settings = QSettings("DustCleaner", "StudioApp")
        self.worker: BatchWorker | None = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        self.tabs = QTabWidget()
        self.work_tab = WorkTab()
        self.settings_tab = SettingsTab(self.settings)

        self.tabs.addTab(self.work_tab, "Обработка")
        self.tabs.addTab(self.settings_tab, "Настройки")
        layout.addWidget(self.tabs)

        self.work_tab.start_requested.connect(self.start_processing)
        self.work_tab.stop_requested.connect(self.stop_processing)
        self.work_tab.shutdown_server_requested.connect(self.settings_tab.remote_shutdown)

    def start_processing(self):
        files = self.work_tab.selected_files
        if not files:
            QMessageBox.warning(self, "Внимание", "Сначала выберите файлы или папку.")
            return

        cfg = self.settings_tab.get_config()
        optimal_workers, diag_msg, warning_msg = calculate_optimal_workers(
            user_max=cfg["workers"],
            adaptive=cfg["adaptive"]
        )

        if warning_msg:
            reply = QMessageBox.warning(
                self,
                "Предупреждение о памяти (ОЗУ)",
                warning_msg + "\n\nПродолжить обработку с безопасным числом потоков?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes
            )
            if reply == QMessageBox.StandardButton.No:
                return

        custom_out = self.work_tab.out_dir_edit.text().strip()
        video_all, target_names = self.work_tab.get_video_targets()

        tasks = []
        for fpath in files:
            out_dir = Path(custom_out) if custom_out else (fpath.parent / "output")
            out_dir.mkdir(parents=True, exist_ok=True)
            need_video = video_all or (fpath.name.lower() in target_names) or (fpath.stem.lower() in target_names)

            tasks.append({
                "input_path": str(fpath),
                "output_dir": str(out_dir),
                "record_video": need_video, "mask_preview_only": self.work_tab.chk_mask_preview.isChecked(), "save_debug_logs": self.work_tab.chk_save_logs.isChecked(),
                "gamma": cfg["gamma"],
                "padding": cfg["padding"], "seg_mode": cfg["seg_mode"], "lan_server_url": cfg["lan_server_url"], "bg_confidence": cfg["bg_confidence"],
            })

        actual_workers = min(optimal_workers, len(tasks))

        self.work_tab.progress_bar.setMaximum(len(tasks))
        self.work_tab.progress_bar.setValue(0)
        self.work_tab.log_output.clear()
        self.work_tab.log_output.append(diag_msg)
        self.work_tab.set_running_state(True)

        self.worker = BatchWorker(tasks, max_workers=actual_workers)
        self.worker.progress_updated.connect(self._on_progress)
        self.worker.finished_all.connect(self._on_finished)
        self.worker.start()

    def stop_processing(self):
        if self.worker:
            self.worker.cancel()
            self.work_tab.log_output.append("Остановка процессов...")
            self.work_tab.btn_stop.setEnabled(False)

    def _on_progress(self, current: int, total: int, msg: str):
        self.work_tab.progress_bar.setValue(current)
        self.work_tab.log_output.append(msg)

    def _on_finished(self):
        self.work_tab.log_output.append("=== Готово! ===")
        self.work_tab.set_running_state(False)


    def closeEvent(self, event):
        if hasattr(self, "worker") and self.worker is not None:
            self.worker.cancel()
            self.worker.wait(500)
        event.accept()
