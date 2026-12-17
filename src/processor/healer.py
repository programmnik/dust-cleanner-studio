import cv2
import numpy as np
import math
import random
from .zones import adjust_gamma
from .detector import TaskInstruction

def draw_brush_cursor(frame: np.ndarray, x: int, y: int, radius: int, active: bool = False):
    color = (0, 230, 110) if active else (255, 255, 255)
    cv2.circle(frame, (x, y), radius, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), radius, color, 1, cv2.LINE_AA)
    cv2.line(frame, (x - 3, y), (x + 3, y), color, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y - 3), (x, y + 3), color, 1, cv2.LINE_AA)

def _build_safe_clean_reference(
    roi_img: np.ndarray,
    roi_mask: np.ndarray,
    roi_dev: np.ndarray,
    near_device: bool,
    radius: int
) -> np.ndarray:
    """
    Строит эталонный чистый фон, физически изолируя маску мыши (roi_dev),
    чтобы с неё нельзя было взять цвет и избежать «расплывания» тёмного контура.
    """
    # Расширяем запрет донорства ещё на 3 px от маски мыши, чтобы не цеплять антиалиасинг края
    donor_ban = cv2.dilate(roi_dev, np.ones((7, 7), np.uint8))

    ring = cv2.dilate(roi_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(roi_mask))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(donor_ban))

    # Если кольцо слишком близко к мыши, расширяем поиск безопасных доноров
    if np.sum(ring > 0) < 12:
        ring = cv2.dilate(roi_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
        ring = cv2.bitwise_and(ring, cv2.bitwise_not(roi_mask))
        ring = cv2.bitwise_and(ring, cv2.bitwise_not(donor_ban))

    temp_src = roi_img.copy()
    if np.any(ring > 0):
        safe_bg_color = np.median(roi_img[ring > 0], axis=0).astype(np.uint8)
        if np.any(donor_ban > 0):
            temp_src[donor_ban > 0] = safe_bg_color

    if near_device and np.sum(ring > 0) >= 8:
        ry, rx = np.where(ring > 0)
        my, mx = np.where(roi_mask > 0)
        A_fit = np.column_stack([rx.astype(np.float32), ry.astype(np.float32), np.ones_like(rx, dtype=np.float32)])
        A_pred = np.column_stack([mx.astype(np.float32), my.astype(np.float32), np.ones_like(mx, dtype=np.float32)])

        result = roi_img.copy()
        for ch in range(3):
            vals = roi_img[ry, rx, ch].astype(np.float32)
            coeffs, _, _, _ = np.linalg.lstsq(A_fit, vals, rcond=None)
            pred = A_pred @ coeffs
            res_std = min(1.5, max(0.35, float(np.std(vals - (A_fit @ coeffs))) * 0.65))
            noise = np.random.normal(0, res_std, size=len(pred)).astype(np.float32)
            result[my, mx, ch] = np.clip(pred + noise, 0, 255).astype(np.uint8)
        return result

    inpaint_r = min(16, max(5, int(radius * 0.4)))
    return cv2.inpaint(temp_src, roi_mask, inpaint_r, cv2.INPAINT_TELEA)

def _verify_spot_cleaned(roi_img: np.ndarray, roi_mask: np.ndarray, target_clean: np.ndarray, gamma_val: float) -> bool:
    if not np.any(roi_mask > 0):
        return True
    L_cur = cv2.cvtColor(adjust_gamma(roi_img, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    L_ref = cv2.cvtColor(adjust_gamma(target_clean, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)

    diff = np.abs(L_cur[roi_mask > 0] - L_ref[roi_mask > 0])
    return (float(np.percentile(diff, 90)) < 1.6) and (float(np.mean(diff)) < 0.85)

def execute_instruction_with_verify(
    working_img: np.ndarray,
    instr: TaskInstruction,
    device_mask: np.ndarray,
    gamma_val: float,
    write_frame_cb,
    pass_label: str
) -> int:
    h, w = working_img.shape[:2]
    bx1, by1, bx2, by2 = instr.bbox
    pad = max(18, int(instr.radius * 0.8))

    x1, y1 = max(0, bx1 - pad), max(0, by1 - pad)
    x2, y2 = min(w, bx2 + pad), min(h, by2 + pad)

    roi_img = working_img[y1:y2, x1:x2].copy()
    roi_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    roi_mask[by1 - y1:by2 - y1, bx1 - x1:bx2 - x1] = instr.local_mask
    roi_dev = device_mask[y1:y2, x1:x2]

    # Физическая защита маски: воркер не может изменить ни 1 пиксель внутри device_mask
    roi_mask[roi_dev > 0] = 0
    if not np.any(roi_mask > 0):
        return 0

    target_clean = _build_safe_clean_reference(roi_img, roi_mask, roi_dev, instr.near_device, instr.radius)

    local_cx = instr.cx - x1
    local_cy = instr.cy - y1
    yy, xx = np.mgrid[0:(y2 - y1), 0:(x2 - x1)].astype(np.float32)
    vx, vy = xx - local_cx, yy - local_cy

    if instr.is_elongated:
        # Для «сосиски» считаем расстояние перпендикулярно главной оси (сжатие с боков к хребту)
        perp_angle = instr.axis_angle + math.pi / 2.0
        dist_metric = np.abs(vx * math.cos(perp_angle) + vy * math.sin(perp_angle))
        max_span = max(2.0, float(np.max(dist_metric[roi_mask > 0])))
    else:
        # Для точки считаем радиальное расстояние от центра (сжатие по кругу)
        dist_metric = np.hypot(vx, vy)
        max_span = max(2.0, float(instr.radius))

    attempts_used = 0
    for attempt in range(instr.max_attempts):
        attempts_used = attempt + 1
        sub_steps = 4
        for s in range(sub_steps):
            progress = (s + 1) / float(sub_steps)
            cur_brush = max(2, int(round(instr.brush_radius * (1.0 - 0.5 * progress))))
            blur_sz = max(3, (cur_brush // 2) * 2 + 1)

            inner_bound = max_span * max(0.0, 1.0 - progress * 1.1)
            step_mask = np.where((roi_mask > 0) & (dist_metric >= inner_bound), 255, 0).astype(np.uint8)
            if not np.any(step_mask > 0):
                step_mask = roi_mask.copy()

            alpha_mask = cv2.GaussianBlur(step_mask.astype(np.float32) / 255.0, (blur_sz, blur_sz), 0)
            blend = 0.85 if attempt >= 1 else 0.65
            alpha_3d = (alpha_mask * blend)[:, :, None]

            roi_img = (target_clean.astype(np.float32) * alpha_3d + roi_img.astype(np.float32) * (1.0 - alpha_3d)).astype(np.uint8)
            working_img[y1:y2, x1:x2] = roi_img

            if write_frame_cb is not None:
                if instr.is_elongated:
                    # Движение кисти вдоль вытянутого пятна с заходами с боков
                    along_shift = math.cos(s * 1.5) * (instr.radius * 0.65)
                    side_shift = (1.0 if s % 2 == 0 else -1.0) * max_span * (1.0 - 0.7 * progress)
                    perp_a = instr.axis_angle + math.pi / 2.0
                    bx = instr.cx + int(round(math.cos(instr.axis_angle) * along_shift + math.cos(perp_a) * side_shift))
                    by = instr.cy + int(round(math.sin(instr.axis_angle) * along_shift + math.sin(perp_a) * side_shift))
                else:
                    spiral_r = max(0.5, max_span * (1.0 - 0.8 * progress))
                    if instr.near_device:
                        angle = instr.entry_angle + math.sin(s * 1.4) * (math.pi * 0.55)
                    else:
                        angle = instr.entry_angle + s * (math.pi / 2.0) + random.uniform(-0.15, 0.15)
                    bx = instr.cx + int(round(math.cos(angle) * spiral_r))
                    by = instr.cy + int(round(math.sin(angle) * spiral_r))

                write_frame_cb(adjust_gamma(working_img, gamma_val), pass_label, (bx, by, cur_brush, True))

        if _verify_spot_cleaned(roi_img, roi_mask, target_clean, gamma_val):
            break

    return attempts_used
