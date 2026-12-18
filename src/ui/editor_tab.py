import math
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog, QComboBox, QSpinBox, QLabel, QMessageBox
from .editor_canvas import EditorCanvas
from processor.zones import segment_three_zones
from processor.detector import build_cleaning_plan, TaskInstruction
from processor.healer import execute_instruction_with_verify

class EditorTab(QWidget):
    def __init__(self, get_cfg_cb, parent=None):
        super().__init__(parent)
        self.get_cfg = get_cfg_cb
        self.cur_path: Path | None = None
        self._init_ui()

    def _init_ui(self):
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        btn_open = QPushButton("📂 Открыть фото для правки")
        btn_open.clicked.connect(self._open_photo)
        self.combo_tool = QComboBox()
        self.combo_tool.addItems(["Ластик: удалить метку пятна", "Кисть: добавить пятно", "Кисть: расширить маску мыши", "Ластик: уменьшить маску мыши"])
        self.combo_tool.currentIndexChanged.connect(lambda idx: setattr(self.canvas, "tool_mode", ["erase_spot", "add_spot", "add_dev", "erase_dev"][idx]))
        self.spin_r = QSpinBox()
        self.spin_r.setRange(3, 120)
        self.spin_r.setValue(22)
        self.spin_r.setSuffix(" px")
        self.spin_r.valueChanged.connect(lambda v: setattr(self.canvas, "brush_r", v))

        btn_run = QPushButton("▶ Применить воркер и сохранить")
        btn_run.setStyleSheet("color: #2e7d32; font-weight: bold;")
        btn_run.clicked.connect(self._run_manual_heal)
        for w in (btn_open, self.combo_tool, QLabel("Кисть:"), self.spin_r, btn_run):
            top.addWidget(w)
        lay.addLayout(top)

        self.canvas = EditorCanvas()
        lay.addWidget(self.canvas)
        self.lbl_info = QLabel("Откройте фото: красным показаны пятна для удаления, зелёным — защита мыши.")
        lay.addWidget(self.lbl_info)

    def _open_photo(self):
        f, _ = QFileDialog.getOpenFileName(self, "Выберите фото", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not f:
            return
        self.cur_path = Path(f)
        img = cv2.imread(str(self.cur_path))
        cfg = self.get_cfg()
        dev_mask, _, _ = segment_three_zones(img, device_padding=cfg["padding"], seg_mode=cfg["seg_mode"], bg_confidence=cfg["bg_confidence"], lan_server_url=cfg["lan_server_url"])
        plan = build_cleaning_plan(img, dev_mask, gamma=cfg["gamma"], dust_sens=cfg["dust_sens"], color_sens=cfg["color_sens"], shadow_width_px=cfg["shadow_width_px"], max_shadow_spot=cfg["max_shadow_spot"])
        spot_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        for t in plan:
            x1, y1, x2, y2 = t.bbox
            spot_mask[y1:y2, x1:x2] = np.maximum(spot_mask[y1:y2, x1:x2], t.local_mask)
        self.canvas.load_state(img, dev_mask, spot_mask)
        self.lbl_info.setText(f"{self.cur_path.name}: найдено {len(plan)} объектов. Отредактируйте кистью/ластиком и нажмите «Применить».")

    def _run_manual_heal(self):
        if self.canvas.base_bgr is None or self.cur_path is None:
            return
        cfg = self.get_cfg()
        work = self.canvas.base_bgr.copy()
        dev = self.canvas.device_mask
        spots = cv2.bitwise_and(self.canvas.spot_mask, cv2.bitwise_not(dev))
        dist = cv2.distanceTransform(np.where(dev == 0, 255, 0).astype(np.uint8), cv2.DIST_L2, 5)
        num_l, lbls, stats, cents = cv2.connectedComponentsWithStats(spots, connectivity=8)

        for lbl in range(1, num_l):
            x, y, bw, bh, area = stats[lbl]
            if area < 2:
                continue
            ix, iy = int(round(cents[lbl][0])), int(round(cents[lbl][1]))
            near = float(dist[min(work.shape[0] - 1, iy), min(work.shape[1] - 1, ix)]) < float(cfg["shadow_width_px"])
            l_mask = np.where(lbls[y:y+bh, x:x+bw] == lbl, 255, 0).astype(np.uint8)
            instr = TaskInstruction(ix, iy, max(4, int(math.hypot(bw, bh) * 0.5)), 8, 0.0, 0.0, False, (x, y, x+bw, y+bh), l_mask, float(area), 3.0, near, 4)
            execute_instruction_with_verify(work, instr, dev, cfg["gamma"], None, "", w_cfg=cfg)

        out_dir = self.cur_path.parent / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / self.cur_path.name
        cv2.imwrite(str(out_file), work, [cv2.IMWRITE_JPEG_QUALITY, 98])
        self.canvas.load_state(work, dev, np.zeros_like(spots))
        QMessageBox.information(self, "Готово", f"Сохранено в {out_file}")
