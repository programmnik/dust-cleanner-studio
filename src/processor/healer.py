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

def _fit_plane_patch(roi_img: np.ndarray, roi_mask: np.ndarray, ring_mask: np.ndarray) -> np.ndarray:
    ry, rx = np.where(ring_mask > 0)
    my, mx = np.where(roi_mask > 0)
    if len(ry) < 8 or len(my) == 0:
        return roi_img

    A_fit = np.column_stack([rx.astype(np.float32), ry.astype(np.float32), np.ones_like(rx, dtype=np.float32)])
    A_pred = np.column_stack([mx.astype(np.float32), my.astype(np.float32), np.ones_like(mx, dtype=np.float32)])

    result = roi_img.copy()
    for ch in range(3):
        vals = roi_img[ry, rx, ch].astype(np.float32)
        coeffs, _, _, _ = np.linalg.lstsq(A_fit, vals, rcond=None)
        pred = A_pred @ coeffs
        residual_std = min(1.8, max(0.4, float(np.std(vals - (A_fit @ coeffs))) * 0.7))
        noise = np.random.normal(0, residual_std, size=len(pred)).astype(np.float32)
        result[my, mx, ch] = np.clip(pred + noise, 0, 255).astype(np.uint8)

    return result

def _measure_remaining_dirty_area(roi_img: np.ndarray, roi_mask: np.ndarray, target_clean_roi: np.ndarray, gamma_val: float) -> int:
    """
    Просчитывает оставшуюся площадь грязи (в пикселях) внутри маски
    по сравнению с эталонным чистым фоном на выкрученной гамме.
    """
    if not np.any(roi_mask > 0):
        return 0
    g_cur = adjust_gamma(roi_img, gamma_val)
    g_clean = adjust_gamma(target_clean_roi, gamma_val)

    L_cur = cv2.cvtColor(g_cur, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    L_clean = cv2.cvtColor(g_clean, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)

    diff = np.abs(L_cur[roi_mask > 0] - L_clean[roi_mask > 0])
    # Считаем пиксель грязным, если он всё ещё отличается от чистого фона > 1.4 единицы
    return int(np.sum(diff > 1.4))

def peel_clean_defect(
    working_img: np.ndarray,
    defect: dict,
    device_mask: np.ndarray,
    gamma_val: float,
    write_frame_cb,
    pass_label: str
):
    h, w = working_img.shape[:2]
    bx1, by1, bx2, by2 = defect["bbox"]
    local_mask = defect["local_mask"]
    cx, cy, radius = defect["cx"], defect["cy"], defect["radius"]
    is_surgical = defect.get("surgical", False)
    contrast = defect.get("contrast", 2.0)

    pad = 8 if is_surgical else max(20, int(radius * 0.75))
    x1, y1 = max(0, bx1 - pad), max(0, by1 - pad)
    x2, y2 = min(w, bx2 + pad), min(h, by2 + pad)

    roi_img = working_img[y1:y2, x1:x2].copy()
    roi_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    roi_mask[by1 - y1:by2 - y1, bx1 - x1:bx2 - x1] = local_mask
    roi_dev = device_mask[y1:y2, x1:x2]

    roi_mask[roi_dev > 0] = 0
    if not np.any(roi_mask > 0):
        return

    ring_sz = 9 if is_surgical else 17
    ring = cv2.dilate(roi_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_sz, ring_sz)))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(roi_mask))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(roi_dev))

    if is_surgical:
        target_clean_roi = _fit_plane_patch(roi_img, roi_mask, ring)
    else:
        temp_src = roi_img.copy()
        if np.any(ring > 0) and np.any(roi_dev > 0):
            temp_src[roi_dev > 0] = np.median(roi_img[ring > 0], axis=0).astype(np.uint8)
        inpaint_r = min(14, max(5, int(radius * 0.35)))
        target_clean_roi = cv2.inpaint(temp_src, roi_mask, inpaint_r, cv2.INPAINT_TELEA)

    # Определяем минимальное и максимальное число шагов по кругу (4 шага = 1 полный круг)
    # Для тёмных/контрастных пылинок делаем до 3-4 полных кругов (16 шагов) со сближением к центру
    min_steps = 8 if (is_surgical or contrast > 3.5) else 4
    max_steps = 16 if (is_surgical or contrast > 3.5) else 8

    brush_r = 2 if is_surgical else 5
    blur_k = (3, 3) if is_surgical else (7, 7)

    # Локальный центр объекта внутри ROI
    local_cx = cx - x1
    local_cy = cy - y1
    yy, xx = np.mgrid[0:(y2 - y1), 0:(x2 - x1)].astype(np.float32)
    dist_from_center = np.hypot(xx - local_cx, yy - local_cy)
    max_r = max(2.0, float(radius))

    for step in range(max_steps):
        progress = min(1.0, (step + 1) / float(min_steps))
        # Постепенно сжимаем рабочее кольцо от внешнего края к центру (от 1.0 до 0.0)
        inner_bound = max_r * max(0.0, 1.0 - progress * 1.15)
        ring_step_mask = np.where((roi_mask > 0) & (dist_from_center >= inner_bound), 255, 0).astype(np.uint8)
        if not np.any(ring_step_mask > 0):
            ring_step_mask = roi_mask.copy()

        alpha_mask = cv2.GaussianBlur(ring_step_mask.astype(np.float32) / 255.0, blur_k, 0)
        # Постепенное втирание (0.55 на шаг), чтобы на последних кругах довести до 100% чистоты
        blend_alpha = 1.0 if step >= (max_steps - 2) else 0.55
        alpha_3d = (alpha_mask * blend_alpha)[:, :, None]

        roi_img = (target_clean_roi.astype(np.float32) * alpha_3d + roi_img.astype(np.float32) * (1.0 - alpha_3d)).astype(np.uint8)
        working_img[y1:y2, x1:x2] = roi_img

        # Отрисовка движения кисти по сужающейся спирали (4 точки на каждый оборот = 360°)
        if write_frame_cb is not None:
            spiral_r = max(0.5, max_r * (1.0 - 0.85 * progress))
            angle = step * (math.pi / 2.0) + random.uniform(-0.15, 0.15)
            bx = cx + int(round(math.cos(angle) * spiral_r))
            by = cy + int(round(math.sin(angle) * spiral_r))
            write_frame_cb(adjust_gamma(working_img, gamma_val), pass_label, (bx, by, brush_r, True))

        # После выполнения обязательных кругов проверяем оставшуюся площадь грязи:
        # если площадь грязи упала до 0 — прекращаем круги и переходим к следующему объекту
        if step + 1 >= min_steps:
            dirty_area = _measure_remaining_dirty_area(roi_img, roi_mask, target_clean_roi, gamma_val)
            if dirty_area == 0:
                break

    # Финальная контрольная доводка центра, если на последнем шаге оставались единичные пиксели
    final_alpha = cv2.GaussianBlur(roi_mask.astype(np.float32) / 255.0, blur_k, 0)[:, :, None]
    roi_img = (target_clean_roi.astype(np.float32) * final_alpha + roi_img.astype(np.float32) * (1.0 - final_alpha)).astype(np.uint8)
    working_img[y1:y2, x1:x2] = roi_img
