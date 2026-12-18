import math
import tempfile
from pathlib import Path
import cv2
import numpy as np
from processor.zones import segment_three_zones
from processor.detector import build_cleaning_plan, TaskInstruction
from processor.healer import execute_instruction_with_verify

class QmlEditorController:
    def __init__(self):
        self.cur_path: Path | None = None
        self.base_bgr: np.ndarray | None = None
        self.dev_mask: np.ndarray | None = None
        self.spot_mask: np.ndarray | None = None
        self.tool_idx = 0
        self.brush_r = 22
        self._tmp_preview = Path(tempfile.gettempdir()) / "dustcleaner_ed_preview.jpg"

    def open_image(self, path_str: str, cfg: dict) -> str:
        p = Path(path_str)
        if not p.is_file():
            return "Файл не найден"
        self.cur_path = p
        self.base_bgr = cv2.imread(str(p))
        self.dev_mask, _, _ = segment_three_zones(self.base_bgr, device_padding=cfg["padding"], seg_mode=cfg["seg_mode"], bg_confidence=cfg["bg_confidence"], lan_server_url=cfg["lan_server_url"])
        plan = build_cleaning_plan(self.base_bgr, self.dev_mask, gamma=cfg["gamma"], dust_sens=cfg["dust_sens"], color_sens=cfg["color_sens"], shadow_width_px=cfg["shadow_width_px"], max_shadow_spot=cfg["max_shadow_spot"], dust_min_area=cfg["dust_min_area"], broad_scale_px=cfg["broad_scale_px"], broad_max_area=cfg["broad_max_area"], shadow_sens=cfg["shadow_sens"], plane_z_min=cfg["plane_z_min"])
        self.spot_mask = np.zeros(self.base_bgr.shape[:2], dtype=np.uint8)
        for t in plan:
            x1, y1, x2, y2 = t.bbox
            self.spot_mask[y1:y2, x1:x2] = np.maximum(self.spot_mask[y1:y2, x1:x2], t.local_mask)
        self.render_preview()
        return f"{p.name}: найдено {len(plan)} меток"

    def paint_at(self, mx: float, my: float, box_w: float, box_h: float):
        if self.base_bgr is None or box_w <= 1 or box_h <= 1:
            return
        ih, iw = self.base_bgr.shape[:2]
        scale = min(box_w / iw, box_h / ih)
        rw, rh = iw * scale, ih * scale
        ox, oy = (box_w - rw) * 0.5, (box_h - rh) * 0.5
        ix, iy = int((mx - ox) / scale), int((my - oy) / scale)
        if 0 <= ix < iw and 0 <= iy < ih:
            if self.tool_idx == 0: cv2.circle(self.spot_mask, (ix, iy), self.brush_r, 0, -1)
            elif self.tool_idx == 1: cv2.circle(self.spot_mask, (ix, iy), self.brush_r, 255, -1)
            elif self.tool_idx == 2: cv2.circle(self.dev_mask, (ix, iy), self.brush_r, 255, -1)
            elif self.tool_idx == 3: cv2.circle(self.dev_mask, (ix, iy), self.brush_r, 0, -1)
            self.render_preview()

    def render_preview(self) -> str:
        if self.base_bgr is None:
            return ""
        vis = self.base_bgr.copy()
        vis[self.dev_mask > 0] = (vis[self.dev_mask > 0] * 0.5).astype(np.uint8)
        dc, _ = cv2.findContours(self.dev_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, dc, -1, (0, 255, 0), 2)
        ov = vis.copy(); ov[self.spot_mask > 0] = (0, 0, 255)
        vis = cv2.addWeighted(ov, 0.45, vis, 0.55, 0)
        sc, _ = cv2.findContours(self.spot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, sc, -1, (0, 0, 255), 2)
        cv2.imwrite(str(self._tmp_preview), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return self._tmp_preview.as_uri()

    def apply_heal(self, cfg: dict) -> str:
        if self.base_bgr is None or self.cur_path is None:
            return ""
        work, dev = self.base_bgr.copy(), self.dev_mask
        spots = cv2.bitwise_and(self.spot_mask, cv2.bitwise_not(dev))
        dist = cv2.distanceTransform(np.where(dev == 0, 255, 0).astype(np.uint8), cv2.DIST_L2, 5)
        num_l, lbls, stats, cents = cv2.connectedComponentsWithStats(spots, connectivity=8)
        for lbl in range(1, num_l):
            x, y, bw, bh, area = stats[lbl]
            if area < 2: continue
            ix, iy = int(round(cents[lbl][0])), int(round(cents[lbl][1]))
            near = float(dist[min(work.shape[0] - 1, iy), min(work.shape[1] - 1, ix)]) < float(cfg["shadow_width_px"])
            l_mask = np.where(lbls[y:y+bh, x:x+bw] == lbl, 255, 0).astype(np.uint8)
            instr = TaskInstruction(ix, iy, max(4, int(math.hypot(bw, bh) * 0.5)), 8, 0.0, 0.0, False, (x, y, x+bw, y+bh), l_mask, float(area), 3.0, near, 4, "dust")
            execute_instruction_with_verify(work, instr, dev, cfg["gamma"], None, "", w_cfg=cfg)
        out_dir = self.cur_path.parent / "output"; out_dir.mkdir(parents=True, exist_ok=True)
        out_f = out_dir / self.cur_path.name
        cv2.imwrite(str(out_f), work, [cv2.IMWRITE_JPEG_QUALITY, 98])
        self.base_bgr, self.spot_mask = work, np.zeros_like(spots)
        self.render_preview()
        return f"Сохранено: {out_f}"
