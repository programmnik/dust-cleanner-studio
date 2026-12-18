from pathlib import Path
from PySide6.QtWidgets import QMainWindow, QTabWidget, QMessageBox
from .work_tab import WorkTab
from .settings_tab import SettingsTab
from .editor_tab import EditorTab
from resources import calculate_optimal_workers
from worker import BatchWorker

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DustCleaner Studio — Авто-ретушь, LAN-сервер и ручной редактор")
        self.resize(860, 680)
        self.worker: BatchWorker | None = None

        self.tabs = QTabWidget()
        self.work_tab = WorkTab()
        self.settings_tab = SettingsTab()
        self.editor_tab = EditorTab(self.settings_tab.get_config)
        self.tabs.addTab(self.work_tab, "Обработка")
        self.tabs.addTab(self.editor_tab, "Редактор (ручная правка)")
        self.tabs.addTab(self.settings_tab, "Настройки")
        self.setCentralWidget(self.tabs)

        self.work_tab.start_requested.connect(self.start_processing)
        self.work_tab.stop_requested.connect(self.stop_processing)
        self.work_tab.shutdown_server_requested.connect(self.settings_tab.remote_shutdown)

    def start_processing(self):
        files = self.work_tab.selected_files
        if not files:
            QMessageBox.warning(self, "Внимание", "Сначала выберите файлы или папку.")
            return

        cfg = self.settings_tab.get_config()
        workers, diag_msg, warn_msg = calculate_optimal_workers(user_max=cfg["workers"], adaptive=cfg["adaptive"])
        if warn_msg and QMessageBox.warning(self, "Предупреждение ОЗУ", warn_msg, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return

        custom_out = self.work_tab.out_dir_edit.text().strip()
        video_all, target_names = self.work_tab.get_video_targets()
        tasks = []
        for fpath in files:
            if not fpath.is_file():
                self.work_tab.append_log(f"⚠ Пропущен (файл не найден): {fpath}")
                continue
            out_dir = Path(custom_out) if custom_out else (fpath.parent / "output")
            out_dir.mkdir(parents=True, exist_ok=True)
            need_vid = video_all or (fpath.name.lower() in target_names) or (fpath.stem.lower() in target_names)
            t_item = dict(cfg)
            t_item.update({
                "input_path": str(fpath), "output_dir": str(out_dir), "record_video": need_vid,
                "mask_preview_only": self.work_tab.chk_mask_preview.isChecked(),
                "save_debug_logs": self.work_tab.chk_save_logs.isChecked(),
            })
            tasks.append(t_item)

        if not tasks:
            QMessageBox.warning(self, "Внимание", "Ни один из выбранных файлов не найден на диске.")
            return
        self.work_tab.set_running_state(True)
        self.work_tab.progress_bar.setMaximum(len(tasks))
        self.work_tab.progress_bar.setValue(0)
        self.work_tab.append_log(f"--- {diag_msg} | запущено {min(workers, len(tasks))} проц. ---")

        self.worker = BatchWorker(tasks, max_workers=min(workers, len(tasks)))
        self.worker.progress_updated.connect(self._on_progress)
        self.worker.finished_all.connect(self._on_finished)
        self.worker.start()

    def _on_progress(self, done: int, total: int, msg: str):
        self.work_tab.progress_bar.setValue(done)
        self.work_tab.append_log(msg)

    def _on_finished(self):
        self.work_tab.set_running_state(False)
        self.work_tab.append_log("=== Готово! ===")

    def stop_processing(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.work_tab.append_log("Остановка процессов...")

    def closeEvent(self, event):
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait(500)
        event.accept()
