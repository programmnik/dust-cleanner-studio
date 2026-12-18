import cv2
import numpy as np

def detect_shadow_transition_blobs(
    L_clean: np.ndarray,
    A_clean: np.ndarray,
    B_clean: np.ndarray,
    device_mask: np.ndarray,
    dist_map: np.ndarray,
    shadow_width: int,
    sens_pct: int
) -> np.ndarray:
    """
    Отдельный локальный алгоритм для зоны тени возле мыши (без привязки к цвету):
    ищет замкнутые контуры перепада (локальный градиент перехода) на фоне плавной тени.
    """
    in_shadow = (device_mask == 0) & (dist_map <= float(shadow_width))
    if not np.any(in_shadow):
        return np.zeros_like(device_mask)

    # Локальный перепад (разница между узким сглаживанием 5px и локальной окрестностью 29px)
    v = (device_mask == 0).astype(np.float32)
    v5 = cv2.GaussianBlur(v, (5, 5), 0) + 1e-5
    v29 = cv2.GaussianBlur(v, (29, 29), 0) + 1e-5

    dL = np.abs((cv2.GaussianBlur(L_clean * v, (5, 5), 0) / v5) - (cv2.GaussianBlur(L_clean * v, (29, 29), 0) / v29))
    dA = np.abs((cv2.GaussianBlur(A_clean * v, (5, 5), 0) / v5) - (cv2.GaussianBlur(A_clean * v, (29, 29), 0) / v29))
    dB = np.abs((cv2.GaussianBlur(B_clean * v, (5, 5), 0) / v5) - (cv2.GaussianBlur(B_clean * v, (29, 29), 0) / v29))

    # Объединяем яркостный и цветовой переход в единую карту локального контраста перехода
    trans_map = np.hypot(dL, np.hypot(dA, dB) * 1.6)

    sh_vals = trans_map[in_shadow]
    sh_noise = max(0.85, float(np.median(sh_vals) * 1.4826))
    # Чем выше чувствительность (10..100%), тем ниже порог перехода
    scale = max(0.55, 2.35 - (sens_pct / 100.0) * 1.65)
    thresh = max(1.6, sh_noise * scale)

    raw_blobs = np.where(in_shadow & (trans_map > thresh), 255, 0).astype(np.uint8)
    # Склеиваем близкие части одного пятна и отсекаем одиночный 1-пиксельный шум матрицы
    raw_blobs = cv2.morphologyEx(raw_blobs, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    raw_blobs = cv2.morphologyEx(raw_blobs, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    raw_blobs[device_mask > 0] = 0
    return raw_blobs
