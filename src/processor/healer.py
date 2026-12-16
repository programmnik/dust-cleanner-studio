import cv2
import numpy as np
import math
import random
from .zones import adjust_gamma


def draw_brush_cursor(frame: np.ndarray, x: int, y: int, radius: int, active: bool = False):
    color = (0, 230, 110) if active else (255, 255, 255)
    cv2.circle(frame, (x, y), radius, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), radius, color, 1, cv2.LINE_AA)
    cv2.line(frame, (x - 3, y), (x + 3, y), color, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y - 3), (x, y + 3), color, 1, cv2.LINE_AA)


def peel_clean_defect(
    working_img: np.ndarray,
    defect: dict,
    device_mask: np.ndarray,
    gamma_val: float,
    write_frame_cb,
    pass_label: str
):
    """
    Послойная очистка объекта от краев к центру («луковицей») с плавным пером
    и отрисовкой движения маленькой кисти по окружности каждого слоя.
    """
    h, w = working_img.shape[:2]
    obj_mask = defect["mask"]
    cx, cy, radius = defect["cx"], defect["cy"], defect["radius"]

    ys, xs = np.where(obj_mask > 0)
    if len(xs) == 0:
        return

    pad = max(24, int(radius * 0.8))
    x1, y1 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x2, y2 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)

    roi_img = working_img[y1:y2, x1:x2].copy()
    roi_mask = obj_mask[y1:y2, x1:x2].copy()
    roi_dev = device_mask[y1:y2, x1:x2]

    ring = cv2.dilate(roi_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(roi_mask))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(roi_dev))

    temp_src = roi_img.copy()
    if np.any(ring > 0) and np.any(roi_dev > 0):
        temp_src[roi_dev > 0] = np.median(roi_img[ring > 0], axis=0).astype(np.uint8)

    inpaint_r = min(14, max(5, int(radius * 0.35)))
    target_clean_roi = cv2.inpaint(temp_src, roi_mask, inpaint_r, cv2.INPAINT_TELEA)

    num_layers = 4 if radius > 14 else 3
    small_brush_r = 5

    for layer in range(num_layers):
        if layer == 0:
            cur_mask = roi_mask.copy()
        else:
            erode_sz = max(3, int((radius / num_layers) * layer) * 2 + 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_sz, erode_sz))
            cur_mask = cv2.erode(roi_mask, kernel, iterations=1)

        if not np.any(cur_mask > 0):
            cur_mask = roi_mask.copy()

        alpha_mask = cv2.GaussianBlur(cur_mask.astype(np.float32) / 255.0, (7, 7), 0)
        strength = (layer + 1) / num_layers
        alpha_3d = (alpha_mask * strength)[:, :, None]

        roi_img = (target_clean_roi.astype(np.float32) * alpha_3d + roi_img.astype(np.float32) * (1.0 - alpha_3d)).astype(np.uint8)
        working_img[y1:y2, x1:x2] = roi_img

        if write_frame_cb is not None:
            cur_r = max(2, int(radius * (1.0 - layer / num_layers)))
            angle = layer * (2.0 * math.pi / num_layers) + random.uniform(-0.3, 0.3)
            bx = cx + int(math.cos(angle) * cur_r * 0.7)
            by = cy + int(math.sin(angle) * cur_r * 0.7)
            write_frame_cb(adjust_gamma(working_img, gamma_val), pass_label, (bx, by, small_brush_r, True))
