from pathlib import Path
from PySide6.QtCore import QObject, Signal, Slot, Property, QUrl
from config_store import load_app_config, save_app_config, reset_app_config
from i18n.loader import load_translations
from resources import calculate_optimal_workers
from worker import BatchWorker
from .lan_client import ping_server, shutdown_server
from .qml_editor_bridge import QmlEditorController

class AppBridge(QObject):
    stateChanged = Signal()

    def __init__(self):
        super().__init__()
        self._cfg = load_app_config()
        self._tr = load_translations(self._cfg.get("ui_lang", "ru"))
        self._files: list[Path] = []
        self._worker: BatchWorker | None = None
        self._ed = QmlEditorController()
        self._ed_url, self._ed_st, self._srv_st = "", "", "Не проверено"
        self._log, self._p_val, self._p_max = "", 0, 1
        self.outDir, self.videoNames = "", ""
        self.maskPreviewOnly = self.videoAll = self.saveLogs = False

    @Property(bool, notify=stateChanged)
    def isDarkTheme(self): return self._cfg.get("ui_theme", "Dark") != "Light"
    @Property(bool, notify=stateChanged)
    def isRunning(self): return self._worker is not None and self._worker.isRunning()
    @Property(int, notify=stateChanged)
    def filesCount(self): return len(self._files)
    @Property(list, notify=stateChanged)
    def fileListModel(self): return [str(p) for p in self._files]
    @Property(str, notify=stateChanged)
    def logText(self): return self._log
    @Property(int, notify=stateChanged)
    def progressVal(self): return self._p_val
    @Property(int, notify=stateChanged)
    def progressMax(self): return self._p_max
    @Property(str, notify=stateChanged)
    def serverStatus(self): return self._srv_st
    @Property(str, notify=stateChanged)
    def editorPreviewUrl(self): return self._ed_url
    @Property(str, notify=stateChanged)
    def editorStatus(self): return self._ed_st
    @Property(int)
    def editorTool(self): return self._ed.tool_idx
    @editorTool.setter
    def editorTool(self, v): self._ed.tool_idx = v
    @Property(int)
    def editorBrush(self): return self._ed.brush_r
    @editorBrush.setter
    def editorBrush(self, v): self._ed.brush_r = v

    @Slot(str, result=str)
    def tr(self, key: str) -> str: return self._tr.get(key, key)
    @Slot(str, result="QVariant")
    def cfg(self, key: str): return self._cfg.get(key)
    @Slot(str, "QVariant")
    def setCfg(self, key: str, val):
        self._cfg[key] = val
        if key == "ui_lang": self._tr = load_translations(str(val))
        self.stateChanged.emit()
    @Slot()
    def saveConfig(self): save_app_config(self._cfg); self._log += "[OK] Настройки сохранены в env/config.json\n"; self.stateChanged.emit()
    @Slot()
    def resetConfig(self): self._cfg = reset_app_config(); self._tr = load_translations(self._cfg["ui_lang"]); self.stateChanged.emit()
    @Slot(QUrl, result=str)
    def urlToPath(self, u: QUrl) -> str: return u.toLocalFile()
    @Slot(list)
    def addFileUrls(self, urls):
        for u in urls:
            p = Path(u.toLocalFile())
            if p.is_file() and p not in self._files: self._files.append(p)
        self.stateChanged.emit()
    @Slot(QUrl)
    def addFolderUrl(self, u: QUrl):
        d = Path(u.toLocalFile())
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and p not in self._files: self._files.append(p)
        self.stateChanged.emit()
    @Slot()
    def clearFiles(self): self._files.clear(); self.stateChanged.emit()
    @Slot()
    def pingLanServer(self): _, self._srv_st = ping_server(self._cfg.get("lan_server_url", "")); self.stateChanged.emit()
    @Slot()
    def shutdownServer(self): _, self._srv_st = shutdown_server(self._cfg.get("lan_server_url", "")); self._log += f"{self._srv_st}\n"; self.stateChanged.emit()
    @Slot(QUrl)
    def openEditorUrl(self, u: QUrl): self._ed_st = self._ed.open_image(u.toLocalFile(), self._cfg); self._ed_url = self._ed._tmp_preview.as_uri() + f"?t={id(self._ed_st)}"; self.stateChanged.emit()
    @Slot(float, float, float, float)
    def editorPaintAt(self, mx, my, bw, bh): self._ed.paint_at(mx, my, bw, bh); self._ed_url = self._ed._tmp_preview.as_uri() + f"?p={int(mx)}_{int(my)}"; self.stateChanged.emit()
    @Slot()
    def applyEditorHeal(self): self._ed_st = self._ed.apply_heal(self._cfg); self._ed_url = self._ed._tmp_preview.as_uri() + "?done=1"; self.stateChanged.emit()

    @Slot()
    def startBatch(self):
        workers, diag, _ = calculate_optimal_workers(user_max=int(self._cfg["workers"]), adaptive=bool(self._cfg["adaptive"]))
        targets = {x.strip().lower() for x in self.videoNames.replace("\n", ",").split(",") if x.strip()}
        tasks = []
        for f in self._files:
            if not f.is_file(): self._log += f"[WARN] Пропущен: {f}\n"; continue
            od = Path(self.outDir.strip()) if self.outDir.strip() else (f.parent / "output"); od.mkdir(parents=True, exist_ok=True)
            t = dict(self._cfg); t.update({"input_path": str(f), "output_dir": str(od), "record_video": self.videoAll or f.name.lower() in targets or f.stem.lower() in targets, "mask_preview_only": self.maskPreviewOnly, "save_debug_logs": self.saveLogs})
            tasks.append(t)
        if not tasks: self.stateChanged.emit(); return
        self._p_val, self._p_max = 0, 100; self._log += f"--- {diag} ---\n"
        self._worker = BatchWorker(tasks, max_workers=min(workers, len(tasks)))
        self._worker.progress_updated.connect(self._on_prog); self._worker.step_logged.connect(self._on_step); self._worker.finished_all.connect(self._on_done); self._worker.start(); self.stateChanged.emit()
    def _on_step(self, msg, pct): self._p_val = pct; self._log += msg + "\n"; self.stateChanged.emit()
    def _on_prog(self, d, t, msg): self._p_val = int(d * 100 / max(1, t)); self._log += msg + "\n"; self.stateChanged.emit()
    def _on_done(self):
        self._log += "=== Готово! ===\n"
        if self.saveLogs and self._files:
            od = Path(self.outDir.strip()) if self.outDir.strip() else (self._files[0].parent / "output")
            od.mkdir(parents=True, exist_ok=True)
            (od / "session_log.txt").write_text(self._log, encoding="utf-8")
        self.stateChanged.emit()
    @Slot()
    def stopBatch(self):
        if self._worker and self._worker.isRunning(): self._worker.cancel()
    @Slot()
    def onWindowClosing(self):
        if self._worker is not None: self._worker.cancel(); self._worker.wait(500)
