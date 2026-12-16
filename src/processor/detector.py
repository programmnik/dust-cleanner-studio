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

    # 1. Детектор мелких пылинок и тонких волосков (медиана 15x15 + TopHat/BlackHat 9x9)
    L_u8 = L.astype(np.uint8)
    L_med = cv2.medianBlur(L_u8, 15).astype(np.float32)
    med_diff = np.abs(L - L_med)

    k_hair = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    morph_hair = cv2.add(
        cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_hair),
        cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_hair)
    ).astype(np.float32)

    dust_map = np.maximum(med_diff, morph_hair * 0.9)

    open_vals = dust_map[dist_map > 60]
    sensor_noise = float(np.median(open_vals) * 1.4826) if len(open_vals) > 0 else 0.65
    sensor_noise = max(sensor_noise, 0.6)

    # 2. Многомасштабный детектор больших и средних мягких пятен
    g_base = cv2.GaussianBlur(L, (21, 21), 0)
    g_mid = cv2.GaussianBlur(L, (75, 75), 0)
    g_wide = cv2.GaussianBlur(L, (161, 161), 0)
    blob_map = np.maximum(np.abs(g_base - g_mid), np.abs(g_base - g_wide))

    # Чувствительные пороги для полной зачистки заметных и слабозаметных пылинок
    mult = 1.0 if pass_idx == 1 else 0.85
    dust_thresh = max(1.55, sensor_noise * 2.3) * mult
    blob_thresh = 1.15 * mult

    # Пыль и волоски ищем уже в 2 px от защитной маски корпуса
    dust_bin = np.where((dist_map >= 2) & (dust_map > dust_thresh), 255, 0).astype(np.uint8)
    # Большие мягкие пятна — от 150 px от корпуса, чтобы не трогать мягкую тень
    blob_bin = np.where((dist_map >= 150) & (blob_map > blob_thresh), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(dust_bin, blob_bin)
    combined[dist_map < 2] = 0

    if visited_mask is not None:
        combined[visited_mask > 0] = 0

    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    large_spots = []
    medium_dust = []
    border_margin = 8
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Ловим даже микропыль от 1 пикселя
        if area < 1:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        ix, iy = int(cx), int(cy)
        d_here = float(dist_map[iy, ix])

        # В зоне тени (до 150 px) разрешаем только пылинки и волоски до 90 px
        if d_here < 150 and area > 90:
            continue
        if area > 45000:
            continue

        pad = 10
        bx1, by1 = max(0, x - pad), max(0, y - pad)
        bx2, by2 = min(w, x + bw + pad), min(h, y + bh + pad)

        core_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
        shifted_cnt = cnt - np.array([bx1, by1])
        cv2.drawContours(core_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)

        if not np.any(core_mask > 0):
            continue

        local_L = L[by1:by2, bx1:bx2]
        ring_mask = cv2.bitwise_and(cv2.dilate(core_mask, ring_kernel), cv2.bitwise_not(core_mask))
        if np.any(ring_mask > 0):
            ring_bg_val = float(np.median(local_L[ring_mask > 0]))
            obj_peak_diff = float(np.max(np.abs(local_L[core_mask > 0] - ring_bg_val)))
        else:
            obj_peak_diff = float(np.max(dust_map[by1:by2, bx1:bx2][core_mask > 0]))

        # Мягкий порог 1.65 по кольцу 9 px для микропыли
        if area < 20 and obj_peak_diff < 1.65:
            continue

        local_mask = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        max_blob = float(np.max(blob_map[by1:by2, bx1:bx2][local_mask > 0]))
        contrast = max(obj_peak_diff, max_blob * 1.6)

        item = {
            "cx": ix,
            "cy": iy,
            "radius": max(int(math.ceil(radius)) + 5, 6),
            "bbox": (bx1, by1, bx2, by2),
            "local_mask": local_mask,
            "area": area,
            "contrast": contrast
        }

        if area >= 90:
            large_spots.append(item)
        else:
            medium_dust.append(item)

    ordered_large = _order_nearest_from_largest(large_spots)
    ordered_dust = _order_nearest_from_largest(medium_dust)

    return (ordered_large + ordered_dust)[:600]
