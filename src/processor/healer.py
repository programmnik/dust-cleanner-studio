import cv2
import numpy as np
import math
import random
from .zones import adjust_gamma
from .detector import TaskInstruction
from .near_healer import build_near_mouse_reference
from .far_healer import build_far_background_reference

def draw_brush_cursor(frame: np.ndarray, x: int, y: int, radius: int, active: bool = False):
    color = (0, 230, 110) if active else (255, 255, 255)
    cv2.circle(frame, (x, y), radius, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), radius, color, 1, cv2.LINE_AA)

def _seam_and_clean_ok(orig_roi: np.ndarray, cur_roi: np.ndarray, work_mask: np.ndarray, target_clean: np.ndarray, gamma_val: float, near_dev: bool) -> tuple[bool, bool]:
    if not np.any(work_mask > 0):
        return True, True
    L_cur = cv2.cvtColor(adjust_gamma(cur_roi, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    L_ref = cv2.cvtColor(adjust_gamma(target_clean, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    diff = np.abs(L_cur[work_mask > 0] - L_ref[work_mask > 0])
    clean_ok = (float(np.max(diff)) < 0.85) and (float(np.mean(diff)) < 0.30)

    if not near_dev:
        return clean_ok, True
    # Проверяем, не создал ли воркер искусственный залом/ступеньку в тени на границе маски
    seam = cv2.bitwise_xor(cv2.dilate(work_mask, np.ones((5, 5), np.uint8)), cv2.erode(work_mask, np.ones((3, 3), np.uint8)))
    if not np.any(seam > 0):
        return clean_ok, True
    g_orig = cv2.Laplacian(cv2.cvtColor(orig_roi, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)
    g_cur = cv2.Laplacian(cv2.cvtColor(cur_roi, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)
    seam_ok = float(np.percentile(np.abs(g_cur[seam > 0]), 90)) <= float(np.percentile(np.abs(g_orig[seam > 0]), 90)) + 2.8
    return clean_ok, seam_ok

def execute_instruction_with_verify(working_img: np.ndarray, instr: TaskInstruction, device_mask: np.ndarray, gamma_val: float, write_frame_cb, pass_label: str, w_cfg: dict | None = None) -> int:
    cfg = w_cfg or {}
    h, w = working_img.shape[:2]
    bx1, by1, bx2, by2 = instr.bbox
    dtype = getattr(instr, "defect_type", "dust")
    if instr.near_device:
        method, donor_r, halo_px = int(cfg.get("near_method", 0)), int(cfg.get("near_donor_r", 8)), int(cfg.get("near_halo_px", 2))
        feather_base, blend_max = int(cfg.get("near_feather", 5)), float(cfg.get("near_blend", 95)) / 100.0
    else:
        method, donor_r, halo_px = int(cfg.get("far_method", 2)), int(cfg.get("far_donor_r", 24)), int(cfg.get("far_halo_px", 6))
        feather_base, blend_max = int(cfg.get("far_feather", 15)), float(cfg.get("far_blend", 98)) / 100.0

    pad = max(32, donor_r + halo_px + int(instr.radius * 1.4))
    x1, y1, x2, y2 = max(0, bx1 - pad), max(0, by1 - pad), min(w, bx2 + pad), min(h, by2 + pad)
    orig_roi = working_img[y1:y2, x1:x2].copy()
    roi_img = orig_roi.copy()
    base_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    base_mask[by1 - y1:by2 - y1, bx1 - x1:bx2 - x1] = instr.local_mask
    roi_dev = device_mask[y1:y2, x1:x2]

    dil_k = 7 if (instr.near_device and dtype == "color_stain") else (5 if instr.near_device else 13)
    work_mask = cv2.dilate(base_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)))
    work_mask[roi_dev > 0] = 0
    if not np.any(work_mask > 0):
        return 0

    strict_fb = False
    target_clean = build_near_mouse_reference(roi_img, work_mask, roi_dev, method, donor_r, halo_px, dtype, False) if instr.near_device else build_far_background_reference(roi_img, work_mask, roi_dev, method, donor_r, halo_px)

    yy, xx = np.mgrid[0:(y2 - y1), 0:(x2 - x1)].astype(np.float32)
    dist_m = np.hypot(xx - (instr.cx - x1), yy - (instr.cy - y1))
    max_span = max(2.0, float(instr.radius + (2 if instr.near_device else 6)))
    sub_steps = 8 if (instr.near_device or dtype != "dust") else 4

    attempts_used = 0
    for attempt in range(instr.max_attempts):
        attempts_used = attempt + 1
        backup_roi = roi_img.copy()
        for s in range(sub_steps):
            prog = (s + 1) / float(sub_steps)
            cur_brush = max(2, int(round(instr.brush_radius * (1.0 - 0.45 * prog))))
            f_sz = max(3, ((feather_base + (4 if strict_fb else 0)) // 2) * 2 + 1)
            step_mask = np.where((work_mask > 0) & (dist_m >= max_span * max(0.0, 1.0 - prog * 1.15)), 255, 0).astype(np.uint8)
            if not np.any(step_mask > 0):
                step_mask = work_mask.copy()

            alpha = cv2.GaussianBlur(step_mask.astype(np.float32) / 255.0, (f_sz, f_sz), 0)
            alpha[roi_dev > 0] = 0.0
            a3 = (alpha * (1.0 if attempt >= 1 else blend_max))[:, :, None]
            roi_img = (target_clean.astype(np.float32) * a3 + roi_img.astype(np.float32) * (1.0 - a3)).astype(np.uint8)
            working_img[y1:y2, x1:x2] = roi_img

            if write_frame_cb is not None:
                ang = instr.entry_angle + (math.sin(s * 1.1) * 1.7 if instr.near_device else s * 1.57 + random.uniform(-0.15, 0.15))
                r_cur = max(0.5, max_span * (1.0 - 0.8 * prog))
                write_frame_cb(adjust_gamma(working_img, gamma_val), pass_label, (instr.cx + int(round(math.cos(ang) * r_cur)), instr.cy + int(round(math.sin(ang) * r_cur)), cur_brush, True))

        clean_ok, seam_ok = _seam_and_clean_ok(orig_roi, roi_img, work_mask, target_clean, gamma_val, instr.near_device)
        if not seam_ok and instr.near_device and not strict_fb:
            # Откатываем действие при поломке тени и переделываем аккуратнее!
            roi_img = backup_roi.copy()
            working_img[y1:y2, x1:x2] = roi_img
            strict_fb = True
            target_clean = build_near_mouse_reference(roi_img, work_mask, roi_dev, method, donor_r, halo_px, dtype, True)
            continue
        if clean_ok:
            break
    return attempts_used
