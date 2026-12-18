import cv2
import numpy as np

def detect_shadow_transition_blobs(
    L_c: np.ndarray, A_c: np.ndarray, B_c: np.ndarray,
    device_mask: np.ndarray, dist_map: np.ndarray,
    shadow_width: int, sens_pct: int, color_sens: int = 68
) -> tuple[np.ndarray, np.ndarray]:
    # Отступаем на 8 px от провода и корпуса, чтобы не выгрызать естественную контактную тень
    in_shadow = (device_mask == 0) & (dist_map >= 16.0) & (dist_map <= float(shadow_width))
    if not np.any(in_shadow):
        z = np.zeros_like(device_mask)
        return z, z

    bg_u8 = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    _, nearest_idx = cv2.distanceTransformWithLabels(bg_u8, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    bg_ys, bg_xs = np.where(device_mask == 0)
    if len(bg_ys) == 0:
        z = np.zeros_like(device_mask)
        return z, z

    def _res(ch: np.ndarray, k_wide: int) -> np.ndarray:
        filled = ch.copy()
        dev_b = device_mask > 0
        if np.any(dev_b):
            idx = np.clip(nearest_idx[dev_b] - 1, 0, len(bg_ys) - 1)
            filled[dev_b] = ch[bg_ys[idx], bg_xs[idx]]
        return np.abs(cv2.GaussianBlur(filled, (5, 5), 0) - cv2.GaussianBlur(filled, (k_wide, k_wide), 0))

    dL = _res(L_c, 25)
    dC = np.hypot(_res(A_c, 45), _res(B_c, 45))

    # Цветные пятна в тени (строго цвет доминирует над яркостью: dC > dL * 1.15)
    c_noise = max(0.60, float(np.median(dC[in_shadow]) * 1.4826))
    c_th = max(1.65, c_noise * max(0.85, 2.55 - (color_sens / 100.0) * 1.50))
    color_sh = np.where(in_shadow & (dC > c_th) & (dC > dL * 1.15), 255, 0).astype(np.uint8)
    color_sh = cv2.morphologyEx(color_sh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    # Серые соринки в тени — только компактные контрастные точки, без длинных теней
    l_noise = max(1.25, float(np.median(dL[in_shadow]) * 1.4826))
    l_th = max(3.80, l_noise * max(1.25, 3.20 - (sens_pct / 100.0) * 1.75))
    gray_sh = np.where(in_shadow & (dL > l_th), 255, 0).astype(np.uint8)
    gray_sh = cv2.morphologyEx(gray_sh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    color_sh[device_mask > 0] = 0
    gray_sh[device_mask > 0] = 0
    return color_sh, gray_sh
