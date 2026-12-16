import os
import cv2
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def segment_three_zones(img: np.ndarray, device_padding: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    blurred = cv2.GaussianBlur(img, (9, 9), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    border_a = np.concatenate([A[10, :], A[-10, :], A[:, 10], A[:, -10]])
    border_b = np.concatenate([B[10, :], B[-10, :], B[:, 10], B[:, -10]])
    bg_a = np.median(border_a)
    bg_b = np.median(border_b)

    color_diff = np.hypot(A.astype(np.float32) - bg_a, B.astype(np.float32) - bg_b)
    # Отсекаем только бежевый пластик (color_diff > 2.7) и реально чёрный кабель/штекер (L < 48),
    # чтобы тень вокруг корпуса (L ~ 60..110) оставалась открытой для хирургической чистки
    raw_dev = np.where((color_diff > 2.7) | (L < 48), 255, 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    clean_dev = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 1200:
            clean_dev[labels == i] = 255

    # Мягкое закрытие (15x15) только для стыков кнопок без закрашивания вогнутых изгибов корпуса
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    clean_dev = cv2.morphologyEx(clean_dev, cv2.MORPH_CLOSE, close_k)

    # Заливаем только мелкие внутренние дырки (< 600 px) внутри корпуса, не трогая внешние выемки
    inv_dev = cv2.bitwise_not(clean_dev)
    h_num, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(inv_dev, connectivity=8)
    for i in range(1, h_num):
        if h_stats[i, cv2.CC_STAT_AREA] < 600:
            clean_dev[h_labels == i] = 255

    pad = max(4, min(int(device_padding), 6))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    near_dev = cv2.dilate(device_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (141, 141)))
    shadow_mask = cv2.bitwise_and(near_dev, cv2.bitwise_not(device_mask))
    open_bg_mask = cv2.bitwise_and(cv2.bitwise_not(near_dev), cv2.bitwise_not(device_mask))

    return device_mask, shadow_mask, open_bg_mask
