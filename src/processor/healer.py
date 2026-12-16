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
    """
    Восстанавливает градиент тени линейной плоскостью по кольцу вокруг пылинки,
    чтобы в тени не появлялись светлые круглые пятна.
    """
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
        # Добавляем легкий естественный микрошум кольца, чтобы заплатка не была стерильной
        residual_std = min(1.8, max(0.4, float(np.std(vals - (A_fit @ coeffs))) * 0.7))
        noise = np.random.normal(0, residual_std, size=len(pred)).astype(np.float32)
        result[my, mx, ch] = np.clip(pred + noise, 0, 255).astype(np.uint8)

    return result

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
        # В тени и рядом с мышью восстанавливаем плавный градиент тени плоскостью без светлых пятен
        target_clean_roi = _fit_plane_patch(roi_img, roi_mask, ring)
    else:
        temp_src = roi_img.copy()
        if np.any(ring > 0) and np.any(roi_dev > 0):
            temp_src[roi_dev > 0] = np.median(roi_img[ring > 0], axis=0).astype(np.uint8)
        inpaint_r = min(14, max(5, int(radius * 0.35)))
        target_clean_roi = cv2.inpaint(temp_src, roi_mask, inpaint_r, cv2.INPAINT_TELEA)

    # Чем темнее и контрастнее пылинка, тем больше круговых проходов делаем вокруг неё (от 3 до 5),
    # чтобы она полностью исчезла, а не просто потускнела
    if contrast > 5.0:
        num_layers = 5
    elif contrast > 3.0 or is_surgical:
        num_layers = 4
    else:
        num_layers = 3

    brush_r = 2 if is_surgical else 5
    blur_k = (3, 3) if is_surgical else (7, 7)

    for layer in range(num_layers):
        if layer == 0:
            cur_mask = roi_mask.copy()
        else:
            erode_sz = max(3, int((radius / num_layers) * layer) * 2 + 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_sz, erode_sz))
            cur_mask = cv2.erode(roi_mask, kernel, iterations=1)

        if not np.any(cur_mask > 0):
            cur_mask = roi_mask.copy()

        alpha_mask = cv2.GaussianBlur(cur_mask.astype(np.float32) / 255.0, blur_k, 0)
        # На последних двух слоях доводим прозрачность до 100%, чтобы не оставалось остатка
        strength = 1.0 if layer >= (num_layers - 2) else (layer + 1) / (num_layers - 1)
        alpha_3d = (alpha_mask * strength)[:, :, None]

        roi_img = (target_clean_roi.astype(np.float32) * alpha_3d + roi_img.astype(np.float32) * (1.0 - alpha_3d)).astype(np.uint8)
        working_img[y1:y2, x1:x2] = roi_img

        if write_frame_cb is not None:
            cur_r = max(1, int(radius * (1.0 - 0.5 * layer / num_layers)))
            angle = layer * (2.0 * math.pi / 3.0) + random.uniform(-0.25, 0.25)
            bx = cx + int(math.cos(angle) * cur_r * 0.75)
            by = cy + int(math.sin(angle) * cur_r * 0.75)
            write_frame_cb(adjust_gamma(working_img, gamma_val), pass_label, (bx, by, brush_r, True))
