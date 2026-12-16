import cv2
import numpy as np
import math
from .zones import adjust_gamma

def _order_nearest_from_largest(items: list[dict]) -> list[dict]:
    if not items:
        return []
    items.sort(key=lambda d: (d["area"], d["contrast"]), reverse=True)
    ordered = [items.pop(0)]
    while items:
        lx, ly = ordered[-1]["cx"], ordered[-1]["cy"]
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

    # 1. Детектор мелких пылинок и волосков (медиана 19x19)
    L_med = cv2.medianBlur(L.astype(np.uint8), 19).astype(np.float32)
    dust_map = np.abs(L - L_med)

    open_vals = dust_map[dist_map > 35]
    sensor_noise = float(np.median(open_vals) * 1.4826) if len(open_vals) > 0 else 0.8
    sensor_noise = max(sensor_noise, 0.75)

    # 2. Многомасштабный детектор больших и средних мягких пятен (DoG 21 vs 75 и 21 vs 161)
    # Слегка сглаживаем зерно матрицы (21x21), чтобы сгруппированные слабоконтрастные пятна выделялись чисто
    g_base = cv2.GaussianBlur(L, (21, 21), 0)
    g_mid = cv2.GaussianBlur(L, (75, 75), 0)
    g_wide = cv2.GaussianBlur(L, (161, 161), 0)
    blob_map = np.maximum(np.abs(g_base - g_mid), np.abs(g_base - g_wide))

    # Строгий порог для мелкой пыли (отсекает шум), но мягкий для больших сгруппированных пятен
    mult = 1.0 if pass_idx == 1 else 0.85
    dust_thresh = max(2.6, sensor_noise * 3.5) * mult
    blob_thresh = 1.15 * mult

    dust_bin = np.where((dist_map >= 5) & (dust_map > dust_thresh), 255, 0).astype(np.uint8)
    blob_bin = np.where((dist_map >= 28) & (blob_map > blob_thresh), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(dust_bin, blob_bin)
    combined[dist_map < 5] = 0

    if visited_mask is not None:
        combined[visited_mask > 0] = 0

    # Объединяем близкие фрагменты одного большого пятна
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    large_spots = []
    medium_dust = []
    border_margin = 10

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 5:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        ix, iy = int(cx), int(cy)
        d_here = float(dist_map[iy, ix])

        # В полутени у мыши — только четкие соринки, на открытом фоне — пятна любого размера до 45000 px
        if d_here < 60 and area > 200:
            continue
        if area > 45000:
            continue

        pad = 8
        bx1, by1 = max(0, x - pad), max(0, y - pad)
        bx2, by2 = min(w, x + bw + pad), min(h, y + bh + pad)

        local_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
        shifted_cnt = cnt - np.array([bx1, by1])
        cv2.drawContours(local_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)
        local_mask = cv2.dilate(local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

        if not np.any(local_mask > 0):
            continue

        max_dust = float(np.max(dust_map[by1:by2, bx1:bx2][local_mask > 0]))
        max_blob = float(np.max(blob_map[by1:by2, bx1:bx2][local_mask > 0]))
        contrast = max(max_dust, max_blob * 1.6)

        # Защита от шума только для очень мелких объектов (< 25 px):
        # если объект большой (>= 80 px), он уже сгруппирован и принимается даже при слабом контрасте!
        if area < 25 and max_dust < (dust_thresh * 1.15):
            continue
        if 25 <= area < 80 and max_dust < dust_thresh and max_blob < 1.45:
            continue

        item = {
            "cx": ix,
            "cy": iy,
            "radius": max(int(math.ceil(radius)) + 6, 7),
            "bbox": (bx1, by1, bx2, by2),
            "local_mask": local_mask,
            "area": area,
            "contrast": contrast
        }

        if area >= 80:
            large_spots.append(item)
        else:
            medium_dust.append(item)

    ordered_large = _order_nearest_from_largest(large_spots)
    ordered_dust = _order_nearest_from_largest(medium_dust)

    return (ordered_large + ordered_dust)[:250]
