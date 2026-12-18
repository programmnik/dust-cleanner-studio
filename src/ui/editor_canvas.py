import cv2
import numpy as np
from PySide6.QtWidgets import QLabel
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import Qt

class EditorCanvas(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 360)
        self.setStyleSheet("background: #1e1e1e; border: 1px solid #444;")
        self.base_bgr: np.ndarray | None = None
        self.device_mask: np.ndarray | None = None
        self.spot_mask: np.ndarray | None = None
        self.tool_mode = "erase_spot"
        self.brush_r = 18
        self._drawing = False

    def load_state(self, img_bgr: np.ndarray, dev_mask: np.ndarray, spot_mask: np.ndarray):
        self.base_bgr = img_bgr.copy()
        self.device_mask = dev_mask.copy()
        self.spot_mask = spot_mask.copy()
        self.refresh_view()

    def _map_to_img(self, pos) -> tuple[int, int] | None:
        if self.base_bgr is None or self.pixmap() is None:
            return None
        pw, ph = self.pixmap().width(), self.pixmap().height()
        ox, oy = (self.width() - pw) // 2, (self.height() - ph) // 2
        rx, ry = pos.x() - ox, pos.y() - oy
        if rx < 0 or ry < 0 or rx >= pw or ry >= ph:
            return None
        ih, iw = self.base_bgr.shape[:2]
        return int(rx * iw / pw), int(ry * ih / ph)

    def _apply_brush(self, pt: tuple[int, int]):
        if self.tool_mode == "add_spot":
            cv2.circle(self.spot_mask, pt, self.brush_r, 255, -1)
        elif self.tool_mode == "erase_spot":
            cv2.circle(self.spot_mask, pt, self.brush_r, 0, -1)
        elif self.tool_mode == "add_dev":
            cv2.circle(self.device_mask, pt, self.brush_r, 255, -1)
        elif self.tool_mode == "erase_dev":
            cv2.circle(self.device_mask, pt, self.brush_r, 0, -1)
        self.refresh_view()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self.base_bgr is not None:
            pt = self._map_to_img(ev.pos())
            if pt:
                self._drawing = True
                self._apply_brush(pt)

    def mouseMoveEvent(self, ev):
        if self._drawing:
            pt = self._map_to_img(ev.pos())
            if pt:
                self._apply_brush(pt)

    def mouseReleaseEvent(self, ev):
        self._drawing = False

    def refresh_view(self):
        if self.base_bgr is None:
            return
        vis = self.base_bgr.copy()
        vis[self.device_mask > 0] = (vis[self.device_mask > 0] * 0.5).astype(np.uint8)
        dc, _ = cv2.findContours(self.device_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, dc, -1, (0, 255, 0), 2)

        overlay = vis.copy()
        overlay[self.spot_mask > 0] = (0, 0, 255)
        vis = cv2.addWeighted(overlay, 0.45, vis, 0.55, 0)
        sc, _ = cv2.findContours(self.spot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, sc, -1, (0, 0, 255), 2)

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(qimg).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.refresh_view()
