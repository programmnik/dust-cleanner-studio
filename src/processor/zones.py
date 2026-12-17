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

def segment_three_zones(img: np.ndarray, device_padding: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    sw, sh = w // 2, h // 2
    small_img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small_img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    b_sz = 8
    border_mask = np.zeros((sh, sw), dtype=bool)
    border_mask[:b_sz, :] = True
    border_mask[-b_sz:, :] = True
    border_mask[:, :b_sz] = True
    border_mask[:, -b_sz:] = True

    bg_L = float(np.median(L[border_mask]))
    bg_A = float(np.median(A[border_mask]))
    bg_B = float(np.median(B[border_mask]))

    std_L = max(1.5, float(np.median(np.abs(L[border_mask] - bg_L)) * 1.4826))
    std_AB = max(1.0, float(np.median(np.hypot(A[border_mask] - bg_A, B[border_mask] - bg_B)) * 1.4826))

    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    bg_grad = max(2.0, float(np.percentile(grad_mag[border_mask], 95)))

    color_dist = np.hypot(A - bg_A, B - bg_B) / std_AB
    luma_dist = np.abs(L - bg_L) / std_L

    # Физическая граница корпуса и провода: резкий перепад градиента ИЛИ цветной/очень тёмный материал
    # Мягкая тень имеет низкий grad_mag и нейтральный цвет, поэтому не попадает в барьер
    is_sharp_edge = grad_mag > (bg_grad * 2.8)
    is_colored_body = color_dist > 4.2
    is_solid_body = (L < bg_L * 0.38) & (luma_dist > 15.0)

    barrier = np.where(is_sharp_edge | is_colored_body | is_solid_body, 255, 0).astype(np.uint8)
    barrier = cv2.morphologyEx(barrier, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Заливаем фон от всех 4 углов и середин сторон
    ff_img = barrier.copy()
    ff_mask = np.zeros((sh + 2, sw + 2), dtype=np.uint8)
    seeds = [(2, 2), (sw - 3, 2), (2, sh - 3), (sw - 3, sh - 3), (sw // 2, 2), (sw // 2, sh - 3)]
    for sx, sy in seeds:
        if ff_img[sy, sx] == 0:
            cv2.floodFill(ff_img, ff_mask, (sx, sy), 128)

    raw_dev = np.where(ff_img != 128, 255, 0).astype(np.uint8)

    # Оставляем только крупные связные компоненты устройства (> 300 px на уменьшенной копии)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > 300, 255, 0)
    solid_dev = valid_labels[labels]

    # Отделяем массивный корпус мыши от тонких петель провода через морфологическое открытие (15x15):
    # массивный корпус сохраняется целиком (никаких дырок на металлических валах и белых деталях внутри!),
    # а петли провода остаются открытыми для чистки фона внутри них
    body_core = cv2.morphologyEx(solid_dev, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    body_contours, _ = cv2.findContours(body_core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(solid_dev, body_contours, -1, 255, thickness=cv2.FILLED)

    # Открываем только петли провода (за пределами массивного корпуса), где цвет совпадает с фоном
    cable_zone = cv2.bitwise_and(solid_dev, cv2.bitwise_not(cv2.dilate(body_core, np.ones((15, 15), np.uint8))))
    bg_like = (color_dist < 2.2) & (L > bg_L * 0.78) & (grad_mag < bg_grad * 1.8)
    cable_pockets = np.where((cable_zone > 0) & bg_like, 255, 0).astype(np.uint8)
    solid_dev[cable_pockets > 0] = 0

    clean_dev = cv2.resize(solid_dev, (w, h), interpolation=cv2.INTER_NEAREST)

    # Минимальный защитный буфер 2-3 px, чтобы не цеплять край корпуса, но видеть пыль рядом
    pad = max(2, min(int(device_padding), 4))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    near_dev = cv2.dilate(device_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (241, 241)))
    shadow_mask = cv2.bitwise_and(near_dev, cv2.bitwise_not(device_mask))
    open_bg_mask = cv2.bitwise_and(cv2.bitwise_not(near_dev), cv2.bitwise_not(device_mask))

    return device_mask, shadow_mask, open_bg_mask

def render_mask_preview(img: np.ndarray, device_mask: np.ndarray, defects: list = None) -> np.ndarray:
    preview = img.copy()
    black_layer = np.zeros_like(preview)
    blended = cv2.addWeighted(black_layer, 0.50, preview, 0.50, 0)
    preview = np.where(device_mask[:, :, None] > 0, blended, preview)

    contours, _ = cv2.findContours(device_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, (0, 255, 0), 2, cv2.LINE_AA)

    if defects:
        for d in defects:
            cx = d.cx if hasattr(d, "cx") else d["cx"]
            cy = d.cy if hasattr(d, "cy") else d["cy"]
            r = d.radius if hasattr(d, "radius") else d["radius"]
            cv2.circle(preview, (cx, cy), max(4, r), (0, 0, 255), 2, cv2.LINE_AA)

    return preview
