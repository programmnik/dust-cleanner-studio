import cv2
import numpy as np

def _neutralize_color_keep_shadow_luma(roi_img: np.ndarray, work_mask: np.ndarray, roi_dev: np.ndarray, donor_r: int) -> np.ndarray:
    donor_ban = cv2.dilate(roi_dev, np.ones((9, 9), np.uint8))
    halo_skip = cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    r_k = max(25, donor_r * 3 + 1)
    ring = cv2.bitwise_and(cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_k, r_k))), cv2.bitwise_not(halo_skip))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(donor_ban))

    lab = cv2.cvtColor(roi_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    # Мягко выравниваем яркость пятна по изофоте тени (INPAINT_NS), не трогая саму тень
    temp_L = L.astype(np.uint8).copy()
    if np.any(donor_ban > 0) and np.any(ring > 0):
        temp_L[donor_ban > 0] = int(np.median(L[ring > 0]))
    L_iso = cv2.inpaint(temp_L, work_mask.astype(np.uint8), 6, cv2.INPAINT_NS).astype(np.float32)
    L = np.where(work_mask > 0, L * 0.25 + L_iso * 0.75, L)

    if np.sum(ring > 0) >= 8:
        ry, rx = np.where(ring > 0)
        my, mx = np.where(work_mask > 0)
        A_fit = np.column_stack([rx.astype(np.float32), ry.astype(np.float32), np.ones_like(rx, dtype=np.float32)])
        A_pred = np.column_stack([mx.astype(np.float32), my.astype(np.float32), np.ones_like(mx, dtype=np.float32)])
        for ch in (A, B):
            vals = ch[ry, rx]
            coeffs, _, _, _ = np.linalg.lstsq(A_fit, vals, rcond=None)
            ch[my, mx] = np.clip(A_pred @ coeffs, 0, 255)
    else:
        mask_u8 = work_mask.astype(np.uint8)
        A = cv2.inpaint(A.astype(np.uint8), mask_u8, 9, cv2.INPAINT_NS).astype(np.float32)
        B = cv2.inpaint(B.astype(np.uint8), mask_u8, 9, cv2.INPAINT_NS).astype(np.float32)

    merged = cv2.merge([np.clip(L, 0, 255).astype(np.uint8), A.astype(np.uint8), B.astype(np.uint8)])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

def build_near_mouse_reference(
    roi_img: np.ndarray, work_mask: np.ndarray, roi_dev: np.ndarray,
    method: int, donor_r: int, halo_px: int, defect_type: str = "dust",
    strict_fallback: bool = False, keep_luma_color: bool = True
) -> np.ndarray:
    if defect_type == "color_stain" and keep_luma_color:
        return _neutralize_color_keep_shadow_luma(roi_img, work_mask, roi_dev, donor_r)

    ban_k = 13 if strict_fallback else 9
    donor_ban = cv2.dilate(roi_dev, np.ones((ban_k, ban_k), np.uint8))
    ring_k = 17 if strict_fallback else 11
    near_ring = cv2.bitwise_and(cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_k, ring_k))), cv2.bitwise_not(work_mask))
    near_ring = cv2.bitwise_and(near_ring, cv2.bitwise_not(donor_ban))

    temp_src = roi_img.copy()
    if np.any(donor_ban > 0) and np.any(near_ring > 0):
        temp_src[donor_ban > 0] = np.median(roi_img[near_ring > 0], axis=0).astype(np.uint8)

    inpaint_r = 5 if strict_fallback else max(4, min(9, donor_r))
    flag = cv2.INPAINT_NS if (strict_fallback or method == 0) else cv2.INPAINT_TELEA
    healed = cv2.inpaint(temp_src, work_mask, inpaint_r, flag)
    return np.where(work_mask[:, :, None] > 0, healed, roi_img)
