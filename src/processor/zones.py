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

def segment_three_zones(img: np.ndarray, device_padding: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Адаптивно отделяет устройство (любого цвета: белое, чёрное, серое) от фона и мягкой тени
    на основе статистики рамки кадра и градиентных границ.
    """
    h, w = img.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    # 1. Адаптивный эталон фона по периметру кадра (ширина рамки 15 px)
    b_sz = 15
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:b_sz, :] = True
    border_mask[-b_sz:, :] = True
    border_mask[:, :b_sz] = True
    border_mask[:, -b_sz:] = True

    bg_L = float(np.median(L[border_mask]))
    bg_A = float(np.median(A[border_mask]))
    bg_B = float(np.median(B[border_mask]))

    std_L = max(1.5, float(np.median(np.abs(L[border_mask] - bg_L)) * 1.4826))
    std_AB = max(1.0, float(np.median(np.hypot(A[border_mask] - bg_A, B[border_mask] - bg_B)) * 1.4826))

    # 2. Карта резких физических границ (отделяет даже белую мышь на белом фоне, но пропускает мягкую тень)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    bg_grad = max(2.0, float(np.percentile(grad_mag[border_mask], 95)))

    # Цветовое и резкое яркостное отклонение от фона
    color_dist = np.hypot(A - bg_A, B - bg_B) / std_AB
    luma_dist = np.abs(L - bg_L) / std_L

    # Физический контур устройства: резкий край ИЛИ явный цвет/глубокая непрозрачная чернота корпуса
    is_sharp_edge = grad_mag > (bg_grad * 2.2)
    is_colored_body = color_dist > 4.5
    is_opaque_dark = (L < bg_L * 0.45) & (luma_dist > 12.0)

    barrier = np.where(is_sharp_edge | is_colored_body | is_opaque_dark, 255, 0).astype(np.uint8)
    barrier = cv2.morphologyEx(barrier, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # 3. Заливка от углов кадра: всё, куда свободно затекает фон без пересечения резкого края корпуса — не устройство
    ff_img = barrier.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    seeds = [(5, 5), (w - 6, 5), (5, h - 6), (w - 6, h - 6), (w // 2, 5), (w // 2, h - 6)]
    for sx, sy in seeds:
        if ff_img[sy, sx] == 0:
            cv2.floodFill(ff_img, ff_mask, (sx, sy), 128)

    # Всё, что НЕ залилось (0 или 255) — это тело устройства
    raw_dev = np.where(ff_img != 128, 255, 0).astype(np.uint8)

    # Убираем мелкие пылинки на фоне, оставляя только крупные связные объекты устройства (> 1000 px)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    clean_dev = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 1000:
            clean_dev[labels == i] = 255

    pad = max(5, min(int(device_padding), 8))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    near_dev = cv2.dilate(device_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (161, 161)))
    shadow_mask = cv2.bitwise_and(near_dev, cv2.bitwise_not(device_mask))
    open_bg_mask = cv2.bitwise_and(cv2.bitwise_not(near_dev), cv2.bitwise_not(device_mask))

    return device_mask, shadow_mask, open_bg_mask
