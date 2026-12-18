import cv2
import numpy as np

def build_near_mouse_reference(
    roi_img: np.ndarray, work_mask: np.ndarray, roi_dev: np.ndarray,
    method: int, donor_r: int, halo_px: int
) -> np.ndarray:
    """
    Универсальный реставратор для зоны возле мыши:
    - Для крупных пятен (area >= 120 px, например хвост жёлтой полосы у борта) строит гладкую поверхность
      по боковым донорам вдоль тени, изолируя чёрный край мыши (буфер 9x9).
    - Для мелких соринок в тени использует быструю локальную интерполяцию вдоль изофоты.
    """
    donor_ban = cv2.dilate(roi_dev, np.ones((9, 9), np.uint8))
    spot_area = int(np.sum(work_mask > 0))
    eff_donor_r = max(donor_r, 18) if spot_area >= 120 else donor_r
    eff_halo = max(halo_px, 4) if spot_area >= 120 else halo_px

    h_k = max(1, eff_halo * 2 + 1)
    r_k = max(h_k + 6, (eff_halo + eff_donor_r) * 2 + 1)
    halo_skip = cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (h_k, h_k))) if eff_halo > 0 else work_mask
    ring = cv2.bitwise_and(cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_k, r_k))), cv2.bitwise_not(halo_skip))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(donor_ban))

    # Для крупных пятен возле мыши используем ту же аппроксимацию поверхности, что и на белом фоне!
    if (method == 2 or spot_area >= 120) and np.sum(ring > 0) >= 12:
        ry, rx = np.where(ring > 0)
        my, mx = np.where(work_mask > 0)
        A_fit = np.column_stack([rx.astype(np.float32), ry.astype(np.float32), np.ones_like(rx, dtype=np.float32)])
        A_pred = np.column_stack([mx.astype(np.float32), my.astype(np.float32), np.ones_like(mx, dtype=np.float32)])
        res = roi_img.copy()
        for ch in range(3):
            vals = roi_img[ry, rx, ch].astype(np.float32)
            coeffs, _, _, _ = np.linalg.lstsq(A_fit, vals, rcond=None)
            pred = A_pred @ coeffs
            std = min(0.75, max(0.2, float(np.std(vals - (A_fit @ coeffs))) * 0.35))
            res[my, mx, ch] = np.clip(pred + np.random.normal(0, std, len(pred)), 0, 255).astype(np.uint8)
        return res

    temp_src = roi_img.copy()
    if np.any(donor_ban > 0) and np.any(ring > 0):
        temp_src[donor_ban > 0] = np.median(roi_img[ring > 0], axis=0).astype(np.uint8)
    flag = cv2.INPAINT_NS if method == 0 else cv2.INPAINT_TELEA
    return cv2.inpaint(temp_src, work_mask, max(3, min(16, eff_donor_r)), flag)
