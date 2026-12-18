import cv2
import numpy as np

def detect_broad_stains(
    L_c: np.ndarray,
    A_c: np.ndarray,
    B_c: np.ndarray,
    device_mask: np.ndarray,
    dist_map: np.ndarray,
    shadow_width: int,
    dust_sens: int,
    color_sens: int
) -> np.ndarray:
    """
    Отдельный алгоритм для широких размытых пятен (серых и цветных) любого размера:
    уменьшает карту фона в 4 раза и сравнивает с гладкой фоновой поверхностью (480px в оригинале).
    """
    h, w = device_mask.shape
    sh, sw = max(64, h // 4), max(64, w // 4)

    bg_small = cv2.resize((device_mask == 0).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    dist_small = cv2.resize(dist_map, (sw, sh), interpolation=cv2.INTER_AREA)
    valid_s = (bg_small > 0.5).astype(np.float32)

    # Сглаживаем мелкое зерно (ядро 11 = 44px) и сравниваем с глобальной поверхностью стола (ядро 121 = 484px)
    v11 = cv2.GaussianBlur(valid_s, (11, 11), 0) + 1e-5
    v121 = cv2.GaussianBlur(valid_s, (121, 121), 0) + 1e-5

    def _diff_channel(ch: np.ndarray) -> np.ndarray:
        ch_s = cv2.resize(ch, (sw, sh), interpolation=cv2.INTER_AREA) * valid_s
        local_avg = cv2.GaussianBlur(ch_s, (11, 11), 0) / v11
        global_bg = cv2.GaussianBlur(ch_s, (121, 121), 0) / v121
        return np.abs(local_avg - global_bg)

    dL = _diff_channel(L_c)
    dA = _diff_channel(A_c)
    dB = _diff_channel(B_c)
    dC = np.hypot(dA, dB)

    far_s = dist_small > max(40.0, float(shadow_width) * 0.75)
    if not np.any(far_s):
        return np.zeros_like(device_mask)

    l_noise = max(0.35, float(np.median(dL[far_s]) * 1.4826))
    c_noise = max(0.30, float(np.median(dC[far_s]) * 1.4826))

    l_scale = max(0.65, 2.85 - (dust_sens / 100.0) * 1.95)
    c_scale = max(0.60, 2.75 - (color_sens / 100.0) * 1.95)

    l_blobs = far_s & (dL > max(1.1, l_noise * l_scale))
    c_blobs = far_s & (dC > max(0.9, c_noise * c_scale))

    mask_s = np.where(l_blobs | c_blobs, 255, 0).astype(np.uint8)
    mask_s = cv2.morphologyEx(mask_s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask_s = cv2.morphologyEx(mask_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    full_blobs = cv2.resize(mask_s, (w, h), interpolation=cv2.INTER_NEAREST)
    full_blobs[device_mask > 0] = 0
    return full_blobs
