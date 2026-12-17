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

def _is_enclosed_blob(local_L: np.ndarray, core_mask: np.ndarray, ring_mask: np.ndarray) -> bool:
    """
    Проверяет, является ли крупное пятно замкнутым со всех 4 сторон,
    чтобы не затереть плавный градиент тени под корпусом.
    """
    ys, xs = np.where(core_mask > 0)
    if len(xs) == 0:
        return False
    cy, cx = float(np.mean(ys)), float(np.mean(xs))
    obj_mean = float(np.mean(local_L[core_mask > 0]))

    ry, rx = np.where(ring_mask > 0)
    if len(rx) < 12:
        return False
    r_vals = local_L[ry, rx]

    sectors = [
        r_vals[ry < cy - 1],
        r_vals[ry > cy + 1],
        r_vals[rx < cx - 1],
        r_vals[rx > cx + 1],
    ]
    valid_sectors = [float(np.median(s)) for s in sectors if len(s) >= 2]
    if len(valid_sectors) < 3:
        return False

    diffs = [s_val - obj_mean for s_val in valid_sectors]
    same_sign_count = max(sum(1 for d in diffs if d > 0.55), sum(1 for d in diffs if d < -0.55))
    return same_sign_count >= 3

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

    # Адаптивный выбор гаммы для детекции: если фон очень светлый (L > 180),
    # растягиваем света (gamma = 2.2), чтобы крошки на свету и у тени стали максимально контрастными
    raw_L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    bg_brightness = float(np.median(raw_L[device_mask == 0])) if np.any(device_mask == 0) else 128.0
    detect_gamma = 2.2 if bg_brightness > 180.0 else gamma

    gamma_img = adjust_gamma(img, detect_gamma)
    lab = cv2.cvtColor(gamma_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, _, _ = cv2.split(lab)

    not_device = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_device, cv2.DIST_L2, 5)

    # 1. Детектор мелких и средних крошек (медиана 15x15 + TopHat/BlackHat 9x9)
    L_u8 = L.astype(np.uint8)
    L_med = cv2.medianBlur(L_u8, 15).astype(np.float32)
    med_diff = np.abs(L - L_med)

    k_crumb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    morph_crumb = cv2.add(
        cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_crumb),
        cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_crumb)
    ).astype(np.float32)

    residual_fine = np.maximum(med_diff, morph_crumb * 0.9)

    open_vals = residual_fine[dist_map > 50]
    area_noise = float(np.median(open_vals) * 1.4826) if len(open_vals) > 0 else 0.7
    area_noise = max(area_noise, 0.55)

    # 2. Многомасштабный поиск больших мягких пятен (DoG)
    g_base = cv2.GaussianBlur(L, (19, 19), 0)
    g_mid = cv2.GaussianBlur(L, (71, 71), 0)
    g_wide = cv2.GaussianBlur(L, (151, 151), 0)
    blob_map = np.maximum(np.abs(g_base - g_mid), np.abs(g_base - g_wide))

    mult = 1.0 if pass_idx == 1 else 0.85
    dust_thresh = max(1.45, area_noise * 2.25) * mult
    blob_thresh = max(1.15, area_noise * 1.65) * mult

    dust_bin = np.where((dist_map >= 1) & (residual_fine > dust_thresh), 255, 0).astype(np.uint8)
    blob_bin = np.where((dist_map >= 30) & (blob_map > blob_thresh), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(dust_bin, blob_bin)
    combined[dist_map < 1] = 0

    if visited_mask is not None:
        combined[visited_mask > 0] = 0

    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    large_spots = []
    medium_dust = []
    border_margin = 10
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

    for cnt in contours:
        # Ловим крошки начиная с 1.5 пикселей (отсекая только 1-пиксельный шум)
        pixel_count = cv2.contourArea(cnt)
        if pixel_count < 1.5:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        ix, iy = int(cx), int(cy)
        d_here = float(dist_map[iy, ix])

        # Вдоль тени (dist < 140) разрешаем крошки до 220 px, на открытом фоне — пятна до 45000 px
        if pixel_count > (220 if d_here < 140 else 45000):
            continue

        pad = 12
        bx1, by1 = max(0, x - pad), max(0, y - pad)
        bx2, by2 = min(w, x + bw + pad), min(h, y + bh + pad)

        core_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
        shifted_cnt = cnt - np.array([bx1, by1])
        cv2.drawContours(core_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)
        if not np.any(core_mask > 0):
            continue

        local_L = L[by1:by2, bx1:bx2]
        local_dev = device_mask[by1:by2, bx1:bx2]
        ring_mask = cv2.bitwise_and(cv2.dilate(core_mask, ring_kernel), cv2.bitwise_not(core_mask))
        ring_mask = cv2.bitwise_and(ring_mask, cv2.bitwise_not(local_dev))

        if not np.any(ring_mask > 0):
            continue

        ring_vals = local_L[ring_mask > 0]
        local_bg_med = float(np.median(ring_vals))
        local_bg_noise = max(0.5, float(np.median(np.abs(ring_vals - local_bg_med)) * 1.4826))
        obj_peak_diff = float(np.max(np.abs(local_L[core_mask > 0] - local_bg_med)))

        # Порог 2.1 шума кольца: отсекает хаотичный шум, но пропускает все крошки и соринки
        if obj_peak_diff < (local_bg_noise * 2.1):
            continue

        # Проверку замкнутости (4 сектора) применяем ТОЛЬКО к крупным пятнам (>= 45 px),
        # чтобы мелкие и средние крошки вдоль тени убирались свободно!
        if pixel_count >= 45 and not _is_enclosed_blob(local_L, core_mask, ring_mask):
            continue

        is_surgical = d_here < 145
        dil_sz = 3 if is_surgical else 5
        local_mask = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz)))
        local_mask[local_dev > 0] = 0
        if not np.any(local_mask > 0):
            continue

        item = {
            "cx": ix,
            "cy": iy,
            "radius": max(int(math.ceil(radius)) + (1 if is_surgical else 3), 2 if is_surgical else 4),
            "bbox": (bx1, by1, bx2, by2),
            "local_mask": local_mask,
            "area": pixel_count,
            "contrast": obj_peak_diff,
            "surgical": is_surgical
        }

        if pixel_count >= 75:
            large_spots.append(item)
        else:
            medium_dust.append(item)

    ordered_large = _order_nearest_from_largest(large_spots)
    ordered_dust = _order_nearest_from_largest(medium_dust)
    return (ordered_large + ordered_dust)[:700]
