import cv2
import numpy as np
import math
from .zones import adjust_gamma

def _order_nearest_from_largest(items: list[dict]) -> list[dict]:
    """Начинает с самого крупного объекта в группе и идет по ближайшим соседям."""
    if not items:
        return []
    items.sort(key=lambda d: (d["area"], d["contrast"]), reverse=True)
    ordered = [items.pop(0)]
    while items:
        lx, ly = ordered[-1]["cx"], ordered[-1]["cy"]
        # Учитываем и расстояние, и размер (крупные объекты имеют приоритет)
        nearest = min(
            range(len(items)),
            key=lambda i: math.hypot(items[i]["cx"] - lx, items[i]["cy"] - ly) / (1.0 + math.log1p(items[i]["area"]))
        )
        ordered.append(items.pop(nearest))
    return ordered

def find_closed_gradient_anomalies(
    img: np.ndarray,
    device_mask: np.ndarray,
    shadow_mask: np.ndarray,
    open_bg_mask: np.ndarray,
    gamma: float = 0.40,
    pass_idx: int = 1,
    visited_mask: np.ndarray | None = None
) -> list[dict]:
    h, w = img.shape[:2]
    gamma_img = adjust_gamma(img, gamma)
    lab = cv2.cvtColor(gamma_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, _, _ = cv2.split(lab)

    not_device = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_device, cv2.DIST_L2, 5)

    # 1. Измеряем реальный уровень зерна матрицы (шума) на открытом фоне через MAD
    L_med = cv2.medianBlur(L.astype(np.uint8), 19).astype(np.float32)
    dust_map = np.abs(L - L_med)

    open_vals = dust_map[dist_map > 35]
    sensor_noise = float(np.median(open_vals) * 1.4826) if len(open_vals) > 0 else 0.8
    sensor_noise = max(sensor_noise, 0.75)

    # 2. Детектор крупных и мягких пятен (Difference of Gaussians: 19 vs 101)
    g_small = cv2.GaussianBlur(L, (19, 19), 0)
    g_large = cv2.GaussianBlur(L, (101, 101), 0)
    blob_map = np.abs(g_small - g_large)

    # Пороги отсечения шума матрицы (на 2-м и 3-м кругах чуть чувствительнее для дочистки)
    mult = 1.0 if pass_idx == 1 else 0.85
    dust_thresh = max(2.8, sensor_noise * 3.8) * mult
    blob_thresh = max(1.85, sensor_noise * 2.4) * mult

    dust_bin = np.where((dist_map >= 5) & (dust_map > dust_thresh), 255, 0).astype(np.uint8)
    blob_bin = np.where((dist_map >= 28) & (blob_map > blob_thresh), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(dust_bin, blob_bin)
    combined[dist_map < 5] = 0

    if visited_mask is not None:
        combined[visited_mask > 0] = 0

    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    large_spots = []   # Крупные пятна (area >= 120 px)
    medium_dust = []   # Заметные соринки и мелкие пятна (6 <= area < 120 px)
    border_margin = 10

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Жестко отфильтровываем одиночный шум матрицы (< 6 px)
        if area < 6:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        ix, iy = int(cx), int(cy)
        d_here = float(dist_map[iy, ix])

        # В зоне полутени у мыши разрешаем только четкие соринки (до 180 px)
        if d_here < 60 and area > 180:
            continue
        if area > 28000:
            continue

        pad = 6
        bx1, by1 = max(0, x - pad), max(0, y - pad)
        bx2, by2 = min(w, x + bw + pad), min(h, y + bh + pad)

        local_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
        shifted_cnt = cnt - np.array([bx1, by1])
        cv2.drawContours(local_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)
        local_mask = cv2.dilate(local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        if not np.any(local_mask > 0):
            continue

        max_dust = float(np.max(dust_map[by1:by2, bx1:bx2][local_mask > 0]))
        max_blob = float(np.max(blob_map[by1:by2, bx1:bx2][local_mask > 0]))
        contrast = max(max_dust, max_blob * 1.45)

        # Дополнительный фильтр от зерна: мелкие объекты (6..15 px) обязаны быть достаточно контрастными
        if area < 16 and contrast < (dust_thresh * 1.25):
            continue

        item = {
            "cx": ix,
            "cy": iy,
            "radius": max(int(math.ceil(radius)) + 5, 7),
            "bbox": (bx1, by1, bx2, by2),
            "local_mask": local_mask,
            "area": area,
            "contrast": contrast
        }

        if area >= 120:
            large_spots.append(item)
        else:
            medium_dust.append(item)

    # Сначала идем от самого большого пятна к меньшему, затем переходим к заметным соринкам
    ordered_large = _order_nearest_from_largest(large_spots)
    ordered_dust = _order_nearest_from_largest(medium_dust)

    return (ordered_large + ordered_dust)[:250]
