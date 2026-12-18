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

def _build_safe_clean_reference(roi_img: np.ndarray, work_mask: np.ndarray, roi_dev: np.ndarray, near_device: bool, radius: int) -> np.ndarray:
    donor_ban = cv2.dilate(roi_dev, np.ones((7, 7), np.uint8))
    halo_skip = cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    ring = cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39)))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(halo_skip))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(donor_ban))

    if np.sum(ring > 0) < 12:
        ring = cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55)))
        ring = cv2.bitwise_and(ring, cv2.bitwise_not(work_mask))
        ring = cv2.bitwise_and(ring, cv2.bitwise_not(donor_ban))

    temp_src = roi_img.copy()
    if np.any(ring > 0):
        safe_bg = np.median(roi_img[ring > 0], axis=0).astype(np.uint8)
        if np.any(donor_ban > 0):
            temp_src[donor_ban > 0] = safe_bg

    if near_device and np.sum(ring > 0) >= 8:
        ry, rx = np.where(ring > 0)
        my, mx = np.where(work_mask > 0)
        A_fit = np.column_stack([rx.astype(np.float32), ry.astype(np.float32), np.ones_like(rx, dtype=np.float32)])
        A_pred = np.column_stack([mx.astype(np.float32), my.astype(np.float32), np.ones_like(mx, dtype=np.float32)])
        res = roi_img.copy()
        for ch in range(3):
            vals = roi_img[ry, rx, ch].astype(np.float32)
            coeffs, _, _, _ = np.linalg.lstsq(A_fit, vals, rcond=None)
            pred = A_pred @ coeffs
            std = min(1.1, max(0.25, float(np.std(vals - (A_fit @ coeffs))) * 0.50))
            res[my, mx, ch] = np.clip(pred + np.random.normal(0, std, len(pred)), 0, 255).astype(np.uint8)
        return res

    inpaint_mask = cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    inpaint_mask[donor_ban > 0] = 0
    return cv2.inpaint(temp_src, inpaint_mask, min(22, max(8, int(radius * 0.65))), cv2.INPAINT_TELEA)

def _verify_spot_cleaned(roi_img: np.ndarray, work_mask: np.ndarray, target_clean: np.ndarray, gamma_val: float) -> bool:
    if not np.any(work_mask > 0):
        return True
    L_cur = cv2.cvtColor(adjust_gamma(roi_img, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    L_ref = cv2.cvtColor(adjust_gamma(target_clean, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    diff = np.abs(L_cur[work_mask > 0] - L_ref[work_mask > 0])
    return (float(np.max(diff)) < 0.95) and (float(np.mean(diff)) < 0.40)

def execute_instruction_with_verify(working_img: np.ndarray, instr: TaskInstruction, device_mask: np.ndarray, gamma_val: float, write_frame_cb, pass_label: str) -> int:
    h, w = working_img.shape[:2]
    bx1, by1, bx2, by2 = instr.bbox
    pad = max(32, int(instr.radius * 1.3))
    x1, y1, x2, y2 = max(0, bx1 - pad), max(0, by1 - pad), min(w, bx2 + pad), min(h, by2 + pad)

    roi_img = working_img[y1:y2, x1:x2].copy()
    base_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    base_mask[by1 - y1:by2 - y1, bx1 - x1:bx2 - x1] = instr.local_mask
    roi_dev = device_mask[y1:y2, x1:x2]

    # Воркер расширяет зону работы и проверки на +5 px шире, чем указал детектор
    work_mask = cv2.dilate(base_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    work_mask[roi_dev > 0] = 0
    if not np.any(work_mask > 0):
        return 0

    target_clean = _build_safe_clean_reference(roi_img, work_mask, roi_dev, instr.near_device, instr.radius + 5)
    yy, xx = np.mgrid[0:(y2 - y1), 0:(x2 - x1)].astype(np.float32)
    vx, vy = xx - (instr.cx - x1), yy - (instr.cy - y1)

    if instr.is_elongated:
        perp = instr.axis_angle + math.pi / 2.0
        dist_m = np.abs(vx * math.cos(perp) + vy * math.sin(perp))
        max_span = max(3.0, float(np.max(dist_m[work_mask > 0])))
    else:
        dist_m = np.hypot(vx, vy)
        max_span = max(3.0, float(instr.radius + 5))

    attempts_used = 0
    for attempt in range(instr.max_attempts):
        attempts_used = attempt + 1
        for s in range(4):
            prog = (s + 1) / 4.0
            cur_brush = max(3, int(round((instr.brush_radius + 2) * (1.0 - 0.45 * prog))))
            # Максимально плавное перьевое сглаживание краёв заплатки
            feather_sz = max(9, (cur_brush // 2) * 4 + 1)
            step_mask = np.where((work_mask > 0) & (dist_m >= max_span * max(0.0, 1.0 - prog * 1.15)), 255, 0).astype(np.uint8)
            if not np.any(step_mask > 0):
                step_mask = work_mask.copy()

            alpha = cv2.GaussianBlur(step_mask.astype(np.float32) / 255.0, (feather_sz, feather_sz), 0)
            alpha[roi_dev > 0] = 0.0
            blend = 1.0 if attempt >= 1 else 0.85
            a3 = (alpha * blend)[:, :, None]
            roi_img = (target_clean.astype(np.float32) * a3 + roi_img.astype(np.float32) * (1.0 - a3)).astype(np.uint8)
            working_img[y1:y2, x1:x2] = roi_img

            if write_frame_cb is not None:
                ang = instr.entry_angle + (math.sin(s * 1.4) * 1.7 if instr.near_device else s * 1.57 + random.uniform(-0.15, 0.15))
                r_cur = max(0.5, max_span * (1.0 - 0.8 * prog))
                bx, by = instr.cx + int(round(math.cos(ang) * r_cur)), instr.cy + int(round(math.sin(ang) * r_cur))
                write_frame_cb(adjust_gamma(working_img, gamma_val), pass_label, (bx, by, cur_brush, True))

        if _verify_spot_cleaned(roi_img, work_mask, target_clean, gamma_val):
            break
    return attempts_used
