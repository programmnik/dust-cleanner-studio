import cv2
import numpy as np

def build_far_background_reference(
    roi_img: np.ndarray, work_mask: np.ndarray, roi_dev: np.ndarray,
    method: int, donor_r: int, halo_px: int
) -> np.ndarray:
    """
    Специализированный реставратор для открытого фона вдалеке от мыши:
    строит квадратичную поверхность фона (1, x, y, x^2, xy, y^2) по чистому кольцу.
    """
    donor_ban = cv2.dilate(roi_dev, np.ones((7, 7), np.uint8))
    h_k = max(3, halo_px * 2 + 1)
    r_k = max(h_k + 6, (halo_px + donor_r) * 2 + 1)
    halo_skip = cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (h_k, h_k)))
    ring = cv2.bitwise_and(cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_k, r_k))), cv2.bitwise_not(halo_skip))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(donor_ban))

    if method in (0, 1) or np.sum(ring > 0) < 16:
        temp_src = roi_img.copy()
        if np.any(donor_ban > 0) and np.any(ring > 0):
            temp_src[donor_ban > 0] = np.median(roi_img[ring > 0], axis=0).astype(np.uint8)
        flag = cv2.INPAINT_NS if method == 0 else cv2.INPAINT_TELEA
        return cv2.inpaint(temp_src, work_mask, max(5, min(28, donor_r)), flag)

    ry, rx = np.where(ring > 0)
    my, mx = np.where(work_mask > 0)
    xf, yf = rx.astype(np.float32) / 100.0, ry.astype(np.float32) / 100.0
    xp, yp = mx.astype(np.float32) / 100.0, my.astype(np.float32) / 100.0

    A_fit = np.column_stack([np.ones_like(xf), xf, yf, xf * xf, xf * yf, yf * yf])
    A_pred = np.column_stack([np.ones_like(xp), xp, yp, xp * xp, xp * yp, yp * yp])

    res = roi_img.copy()
    for ch in range(3):
        vals = roi_img[ry, rx, ch].astype(np.float32)
        coeffs, _, _, _ = np.linalg.lstsq(A_fit, vals, rcond=None)
        pred = A_pred @ coeffs
        std = min(0.85, max(0.2, float(np.std(vals - (A_fit @ coeffs))) * 0.40))
        res[my, mx, ch] = np.clip(pred + np.random.normal(0, std, len(pred)), 0, 255).astype(np.uint8)
    return res
