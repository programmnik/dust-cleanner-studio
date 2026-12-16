import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from PySide6.QtCore import QThread, Signal
from processor import process_single_image


class BatchWorker(QThread):
    progress_updated = Signal(int, int, str)
    finished_all = Signal()

    def __init__(self, tasks: list, max_workers: int = 4):
        super().__init__()
        self.tasks = tasks
        self.max_workers = max(1, min(8, max_workers))
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        total = len(self.tasks)
        completed = 0
        ctx = mp.get_context("spawn")

        with ProcessPoolExecutor(
            max_workers=self.max_workers,
            mp_context=ctx,
            max_tasks_per_child=10
        ) as executor:
            futures = {executor.submit(process_single_image, task): task for task in self.tasks}

            for future in as_completed(futures):
                if self._is_cancelled:
                    for f in futures:
                        f.cancel()
                    break

                completed += 1
                try:
                    res = future.result()
                    if res["status"] == "ok":
                        vid_tag = " [ВИДЕО]" if res["video"] else ""
                        msg = f"✔ {res['file']}: убрано — {res['spots_removed']}{vid_tag}"
                    else:
                        msg = f"✖ {res['file']}: {res['msg']}"
                except Exception as e:
                    msg = f"✖ Ошибка процесса: {e}"

                self.progress_updated.emit(completed, total, msg)

        self.finished_all.emit()
