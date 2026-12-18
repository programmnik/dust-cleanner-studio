import cv2
import numpy as np
import math
import random
from .zones import adjust_gamma
from .detector import TaskInstruction
from .near_healer import build_near_mouse_reference
from .far_healer import build_far_background_reference
from .ai_advisor import request_ai_patch_review

def draw_brush_cursor(frame: np.ndarray, x: int, y: int, radius: int, active: bool = False):
    color = (0, 230, 110) if active else (255, 255, 255)
    cv2.circle(frame, (x, y), radius, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), radius, color, 1, cv2.LINE_AA)

def _seam_and_clean_ok(orig_roi: np.ndarray, cur_roi: np.ndarray, work_mask: np.ndarray, target_clean: np.ndarray, gamma_val: float, near_dev: bool) -> tuple[bool, bool]:
    core_chk = cv2.erode(work_mask, np.ones((3, 3), np.uint8))
    chk = core_chk if np.any(core_chk > 0) else work_mask
    if not np.any(chk > 0):
        return True, True
    L_cur = cv2.cvtColor(adjust_gamma(cur_roi, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    L_ref = cv2.cvtColor(adjust_gamma(target_clean, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    diff = np.abs(L_cur[chk > 0] - L_ref[chk > 0])
    clean_ok = (float(np.percentile(diff, 90)) < 0.75) and (float(np.mean(diff)) < 0.35)
    if not near_dev:
        return clean_ok, True
    seam = cv2.bitwise_xor(cv2.dilate(work_mask, np.ones((5, 5), np.uint8)), chk)
    if not np.any(seam > 0):
        return clean_ok, True
    g_orig = cv2.Laplacian(cv2.cvtColor(orig_roi, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)
    g_cur = cv2.Laplacian(cv2.cvtColor(cur_roi, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)
    seam_ok = float(np.percentile(np.abs(g_cur[seam > 0]), 90)) <= float(np.percentile(np.abs(g_orig[seam > 0]), 90)) + 2.2
    return clean_ok, seam_ok

def execute_instruction_with_verify(working_img: np.ndarray, instr: TaskInstruction, device_mask: np.ndarray, gamma_val: float, write_frame_cb, pass_label: str, w_cfg: dict | None = None, ai_stats: dict | None = None) -> int:
    cfg, (h, w) = (w_cfg or {}), working_img.shape[:2]
    bx1, by1, bx2, by2 = instr.bbox
    dtype = getattr(instr, "defect_type", "dust")
    keep_luma = bool(cfg.get("near_keep_luma_color", True))
    use_rollback = bool(cfg.get("near_seam_rollback", True))
    if instr.near_device:
        method, donor_r, halo_px = int(cfg.get("near_method", 0)), int(cfg.get("near_donor_r", 7)), int(cfg.get("near_halo_px", 2))
        feather_base, blend_max = int(cfg.get("near_feather", 5)), float(cfg.get("near_blend", 95)) / 100.0
    else:
        method, donor_r, halo_px = int(cfg.get("far_method", 2)), int(cfg.get("far_donor_r", 24)), int(cfg.get("far_halo_px", 6))
        feather_base, blend_max = int(cfg.get("far_feather", 15)), float(cfg.get("far_blend", 98)) / 100.0

    pad = max(32, donor_r + halo_px + int(instr.radius * 1.4))
    x1, y1, x2, y2 = max(0, bx1 - pad), max(0, by1 - pad), min(w, bx2 + pad), min(h, by2 + pad)
    orig_roi = working_img[y1:y2, x1:x2].copy()
    roi_img, roi_dev = orig_roi.copy(), device_mask[y1:y2, x1:x2]
    base_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    base_mask[by1 - y1:by2 - y1, bx1 - x1:bx2 - x1] = instr.local_mask

    dist_to_dev = cv2.distanceTransform(np.where(roi_dev == 0, 255, 0).astype(np.uint8), cv2.DIST_L2, 5)
    no_touch_zone = dist_to_dev <= 18.0
    work_mask = cv2.dilate(base_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5 if instr.near_device else 13, 5 if instr.near_device else 13)))
    work_mask[no_touch_zone] = 0
    if not np.any(work_mask > 0):
        return 0

    min_d = float(np.min(dist_to_dev[work_mask > 0]))
    safe_feather_cap = max(3, int(min_d) * 2 - 3)
    strict_fb = False
    target_clean = build_near_mouse_reference(roi_img, work_mask, roi_dev, method, donor_r, halo_px, dtype, False, keep_luma) if instr.near_device else build_far_background_reference(roi_img, work_mask, roi_dev, method, donor_r, halo_px)
    yy, xx = np.mgrid[0:(y2 - y1), 0:(x2 - x1)].astype(np.float32)
    dist_m = np.hypot(xx - (instr.cx - x1), yy - (instr.cy - y1))
    max_span = max(2.0, float(instr.radius + (1 if instr.near_device else 6)))
    sub_steps = int(cfg.get("near_sub_steps", 8)) if (write_frame_cb is not None and (instr.near_device or dtype != "dust")) else (4 if instr.near_device else 2)

    critic_on = bool(cfg.get("ai_critic_enabled", True))
    critic_scope = int(cfg.get("ai_critic_scope", 1))  # 0=только тень, 1=тень+пятна, 2=все объекты
    need_critic = critic_on and (critic_scope == 2 or (critic_scope == 1 and (instr.near_device or dtype != "dust")) or (critic_scope == 0 and instr.near_device))

    attempts_used = 0
    for attempt in range(min(2, instr.max_attempts)):
        attempts_used, backup_roi = attempt + 1, roi_img.copy()
        for s in range(sub_steps):
            prog = (s + 1) / float(sub_steps)
            cur_brush = max(2, min(int(min_d) - 2, int(round(instr.brush_radius * (1.0 - 0.45 * prog)))))
            extra_f = max(0, int(instr.radius * 0.35)) if not instr.near_device else 0
            f_sz = max(3, (min(feather_base + extra_f + (2 if strict_fb else 0), safe_feather_cap) // 2) * 2 + 1)
            step_mask = np.where((work_mask > 0) & (dist_m >= max_span * max(0.0, 1.0 - prog * 1.15)), 255, 0).astype(np.uint8)
            if not np.any(step_mask > 0):
                step_mask = work_mask.copy()
            alpha = cv2.GaussianBlur(step_mask.astype(np.float32) / 255.0, (f_sz, f_sz), 0)
            alpha[no_touch_zone] = 0.0
            a3 = (alpha * (1.0 if attempt >= 1 else blend_max))[:, :, None]
            roi_img = (target_clean.astype(np.float32) * a3 + roi_img.astype(np.float32) * (1.0 - a3)).astype(np.uint8)
            working_img[y1:y2, x1:x2] = roi_img
            if write_frame_cb is not None:
                ang = instr.entry_angle + (math.sin(s * 1.1) * 1.7 if instr.near_device else s * 1.57 + random.uniform(-0.15, 0.15))
                r_cur = max(0.5, max_span * (1.0 - 0.8 * prog))
                write_frame_cb(adjust_gamma(working_img, gamma_val), pass_label, (instr.cx + int(round(math.cos(ang) * r_cur)), instr.cy + int(round(math.sin(ang) * r_cur)), cur_brush, True))

        clean_ok, seam_ok = _seam_and_clean_ok(orig_roi, roi_img, work_mask, target_clean, gamma_val, instr.near_device)
        if need_critic:
            v = request_ai_patch_review(cfg.get("lan_server_url", ""), backup_roi, roi_img, roi_dev, float(cfg.get("ai_critic_seam_limit", 32)) / 10.0, float(cfg.get("ai_critic_residue_limit", 45)) / 10.0)
            act = v.get("action", "accept")
            if ai_stats is not None:
                ai_stats[act] = ai_stats.get(act, 0) + 1
                ai_stats["last_reason"] = v.get("reason", act)
            if act == "rollback":
                seam_ok = False
            elif act == "retry":
                clean_ok = False
                method, donor_r = int(v.get("method", method)), int(v.get("donor_r", donor_r))

        if use_rollback and not seam_ok and instr.near_device and not strict_fb:
            roi_img = working_img[y1:y2, x1:x2] = backup_roi.copy()
            strict_fb = True
            target_clean = build_near_mouse_reference(roi_img, work_mask, roi_dev, method, donor_r, halo_px, dtype, True, keep_luma)
            continue
        if clean_ok:
            break
    return attempts_used
