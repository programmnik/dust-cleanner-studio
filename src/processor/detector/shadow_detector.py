import cv2
import numpy as np

def detect_shadow_transition_blobs(
    L_c: np.ndarray,
    A_c: np.ndarray,
    B_c: np.ndarray,
    device_mask: np.ndarray,
    dist_map: np.ndarray,
    shadow_width: int,
    sens_pct: int
) -> np.ndarray:
    """
    Локальный детектор дефектов в асимметричной тени (без радиального усреднения):
    сравнивает каждый пиксель с локальной медианной поверхностью тени (25px),
    исключая пиксели самой мыши.
    """
    in_shadow = (device_mask == 0) & (dist_map >= 6.0) & (dist_map <= float(shadow_width))
    if not np.any(in_shadow):
        return np.zeros_like(device_mask)

    # Заполняем маску мыши ближайшим цветом края тени, чтобы medianBlur не затягивал чёрный корпус
    bg_u8 = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    _, nearest_idx = cv2.distanceTransformWithLabels(bg_u8, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    bg_ys, bg_xs = np.where(device_mask == 0)
    if len(bg_ys) == 0:
        return np.zeros_like(device_mask)

    def _local_residual(ch: np.ndarray) -> np.ndarray:
        filled = ch.copy()
        dev_mask_b = device_mask > 0
        if np.any(dev_mask_b):
            idx = np.clip(nearest_idx[dev_mask_b] - 1, 0, len(bg_ys) - 1)
            filled[dev_mask_b] = ch[bg_ys[idx], bg_xs[idx]]
        # Сравниваем мелкое ядро (5px) с локальной поверхностью тени (31px)
        s5 = cv2.GaussianBlur(filled, (5, 5), 0)
        s31 = cv2.GaussianBlur(filled, (31, 31), 0)
        return np.abs(s5 - s31)

    dL = _local_residual(L_c)
    dA = _local_residual(A_c)
    dB = _local_residual(B_c)
    # Усиливаем цветовой переход (жёлтые пятна в тени) в 2.2 раза
    trans_map = np.maximum(dL, np.hypot(dA, dB) * 2.2)

    sh_vals = trans_map[in_shadow]
    sh_noise = max(0.75, float(np.median(sh_vals) * 1.4826))
    scale = max(0.55, 2.20 - (sens_pct / 100.0) * 1.50)
    thresh = max(1.45, sh_noise * scale)

    raw_blobs = np.where(in_shadow & (trans_map > thresh), 255, 0).astype(np.uint8)
    raw_blobs = cv2.morphologyEx(raw_blobs, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    raw_blobs = cv2.morphologyEx(raw_blobs, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    raw_blobs[device_mask > 0] = 0
    return raw_blobs
