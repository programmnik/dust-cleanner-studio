import cv2
import numpy as np

def detect_shadow_transition_blobs(
    L_c: np.ndarray, A_c: np.ndarray, B_c: np.ndarray,
    device_mask: np.ndarray, dist_map: np.ndarray,
    shadow_width: int, sens_pct: int, color_sens: int = 68
) -> tuple[np.ndarray, np.ndarray]:
    """
    Возвращает две отдельные маски в зоне тени:
    1. color_sh_bin — строгий поиск цветовых пятен (жёлтых/тёплых, не оттенков серого) вплотную к мыши.
    2. gray_sh_bin — мягкий поиск замкнутых серых пятен и нитей в тени (игнорируя плавный градиент тени).
    """
    in_shadow = (device_mask == 0) & (dist_map >= 2.0) & (dist_map <= float(shadow_width))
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

    # 1. Цветовые пятна (не серые: цветовой сдвиг доминирует над яркостным) — строгий захват!
    c_vals = dC[in_shadow]
    c_noise = max(0.45, float(np.median(c_vals) * 1.4826))
    c_th = max(1.05, c_noise * max(0.55, 2.05 - (color_sens / 100.0) * 1.35))
    color_sh = np.where(in_shadow & (dC > c_th) & (dC >= dL * 0.65), 255, 0).astype(np.uint8)
    color_sh = cv2.morphologyEx(color_sh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    # 2. Серые изменения возле мыши — менее строгий порог, чтобы не цеплять плавную тень
    l_vals = dL[in_shadow]
    l_noise = max(1.10, float(np.median(l_vals) * 1.4826))
    l_th = max(2.60, l_noise * max(0.95, 2.75 - (sens_pct / 100.0) * 1.55))
    gray_sh = np.where(in_shadow & (dL > l_th), 255, 0).astype(np.uint8)
    gray_sh = cv2.morphologyEx(gray_sh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    color_sh[device_mask > 0] = 0
    gray_sh[device_mask > 0] = 0
    return color_sh, gray_sh
