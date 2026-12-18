import os
import signal
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from PySide6.QtCore import QThread, Signal
from processor import process_single_image

def _run_task_with_q(task_and_q):
    task_data, log_q = task_and_q
    task_data["_log_q"] = log_q
    return process_single_image(task_data)

class BatchWorker(QThread):
    progress_updated = Signal(int, int, str)
    step_logged = Signal(str, int)
    finished_all = Signal()

    def __init__(self, tasks: list[dict], max_workers: int = 2, parent=None):
        super().__init__(parent)
        self.tasks = tasks
        self.max_workers = max(1, max_workers)
        self._cancelled = False
        self._executor: ProcessPoolExecutor | None = None

    def cancel(self):
        self._cancelled = True
        if self._executor is not None:
            for proc in self._executor._processes.values():
                try:
                    os.kill(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            self._executor.shutdown(wait=False, cancel_futures=True)

    def run(self):
        total = max(1, len(self.tasks))
        done = 0
        in_flight: dict[str, float] = {}
        ctx = mp.get_context("spawn")
        mgr = ctx.Manager()
        log_q = mgr.Queue()
        self._executor = ProcessPoolExecutor(max_workers=self.max_workers, mp_context=ctx, max_tasks_per_child=1)
        try:
            futures = {self._executor.submit(_run_task_with_q, (t, log_q)): t for t in self.tasks}
            while futures and not self._cancelled:
                while not log_q.empty():
                    fname, step_txt, pct = log_q.get_nowait()
                    in_flight[fname] = max(in_flight.get(fname, 0.0), min(99.0, float(pct)) / 100.0)
                    exact_pct = int(round(((done + sum(in_flight.values())) / total) * 100))
                    self.step_logged.emit(f"[{exact_pct:3d}%] {fname} ({int(pct)}%): {step_txt}", exact_pct)

                for fut in [f for f in futures if f.done()]:
                    task = futures.pop(fut)
                    if self._cancelled:
                        break
                    fname = os.path.basename(task["input_path"])
                    in_flight.pop(fname, None)
                    done += 1
                    exact_pct = int(round((done / total) * 100))
                    try:
                        res = fut.result()
                        if res["status"] == "ok":
                            v_txt = " + видео" if res.get("video") else ""
                            msg = f"[{exact_pct:3d}%] [OK] {res['file']}: {res['spots_removed']}{v_txt}"
                        else:
                            msg = f"[{exact_pct:3d}%] [ERR] {res['file']}: {res.get('msg', 'ошибка')}"
                    except Exception as e:
                        msg = f"[{exact_pct:3d}%] [ERR] {fname}: {e}"
                    self.progress_updated.emit(done, total, msg)
                self.msleep(60)
        finally:
            if not self._cancelled and self._executor is not None:
                self._executor.shutdown(wait=True)
            mgr.shutdown()
            self.finished_all.emit()
