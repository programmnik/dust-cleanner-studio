import gc
from pathlib import Path
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from PySide6.QtCore import QThread, Signal
from processor import process_single_image

class BatchWorker(QThread):
    progress_updated = Signal(int, int, str)
    finished_all = Signal()

    def __init__(self, tasks: list, max_workers: int = 2):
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
        task_iter = iter(self.tasks)

        with ProcessPoolExecutor(
            max_workers=self.max_workers,
            mp_context=ctx,
            max_tasks_per_child=3
        ) as executor:
            in_flight = {}

            # Выдаём строго по 1 уникальному фото на каждый свободный воркер
            for _ in range(min(self.max_workers, total)):
                t = next(task_iter, None)
                if t is not None:
                    fname = Path(t["input_path"]).name
                    self.progress_updated.emit(completed, total, f"▶ В работе: {fname}")
                    in_flight[executor.submit(process_single_image, t)] = t

            while in_flight:
                if self._is_cancelled:
                    for f in in_flight:
                        f.cancel()
                    break

                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for future in done:
                    in_flight.pop(future)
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

                    if not self._is_cancelled:
                        next_t = next(task_iter, None)
                        if next_t is not None:
                            fname = Path(next_t["input_path"]).name
                            self.progress_updated.emit(completed, total, f"▶ В работе: {fname}")
                            in_flight[executor.submit(process_single_image, next_t)] = next_t

                gc.collect()

        self.finished_all.emit()
