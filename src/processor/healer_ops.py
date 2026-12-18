import cv2
import numpy as np
from .zones import adjust_gamma

def build_zone_reference(
    roi_img: np.ndarray, work_mask: np.ndarray, roi_dev: np.ndarray,
    method: int, donor_r: int, halo_px: int
) -> np.ndarray:
    donor_ban = cv2.dilate(roi_dev, np.ones((5, 5), np.uint8))
    h_k = max(1, halo_px * 2 + 1)
    r_k = max(h_k + 4, (halo_px + donor_r) * 2 + 1)
    halo_skip = cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (h_k, h_k))) if halo_px > 0 else work_mask
    ring = cv2.bitwise_and(cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_k, r_k))), cv2.bitwise_not(halo_skip))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(donor_ban))

    temp_src = roi_img.copy()
    if np.any(donor_ban > 0) and np.any(ring > 0):
        temp_src[donor_ban > 0] = np.median(roi_img[ring > 0], axis=0).astype(np.uint8)

    if method == 2 and np.sum(ring > 0) >= 8:
        ry, rx = np.where(ring > 0)
        my, mx = np.where(work_mask > 0)
        A_fit = np.column_stack([rx.astype(np.float32), ry.astype(np.float32), np.ones_like(rx, dtype=np.float32)])
        A_pred = np.column_stack([mx.astype(np.float32), my.astype(np.float32), np.ones_like(mx, dtype=np.float32)])
        res = roi_img.copy()
        for ch in range(3):
            vals = roi_img[ry, rx, ch].astype(np.float32)
            coeffs, _, _, _ = np.linalg.lstsq(A_fit, vals, rcond=None)
            pred = A_pred @ coeffs
            std = min(0.95, max(0.2, float(np.std(vals - (A_fit @ coeffs))) * 0.45))
            res[my, mx, ch] = np.clip(pred + np.random.normal(0, std, len(pred)), 0, 255).astype(np.uint8)
        return res

    inpaint_flag = cv2.INPAINT_NS if method == 0 else cv2.INPAINT_TELEA
    return cv2.inpaint(temp_src, work_mask, max(3, min(24, donor_r)), inpaint_flag)

def verify_spot_cleaned(roi_img: np.ndarray, work_mask: np.ndarray, target_clean: np.ndarray, gamma_val: float) -> bool:
    if not np.any(work_mask > 0):
        return True
    L_cur = cv2.cvtColor(adjust_gamma(roi_img, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    L_ref = cv2.cvtColor(adjust_gamma(target_clean, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    diff = np.abs(L_cur[work_mask > 0] - L_ref[work_mask > 0])
    return (float(np.max(diff)) < 0.90) and (float(np.mean(diff)) < 0.35)
