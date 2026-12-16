import cv2
import numpy as np
import math
from .zones import adjust_gamma

def find_closed_gradient_anomalies(
    img: np.ndarray,
    device_mask: np.ndarray,
    shadow_mask: np.ndarray,
    open_bg_mask: np.ndarray,
    gamma: float = 0.40,
    pass_idx: int = 1
) -> list[dict]:
    h, w = img.shape[:2]
    gamma_img = adjust_gamma(img, gamma)
    lab = cv2.cvtColor(gamma_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, _, _ = cv2.split(lab)

    # Расстояние от защищенной зоны мыши (всё, что inside device_mask, имеет dist = 0)
    not_device = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_device, cv2.DIST_L2, 5)

    # 1. Детектор мелкой пыли и волосков (разница с медианным фоном 17x17)
    L_med = cv2.medianBlur(L.astype(np.uint8), 17).astype(np.float32)
    dust_map = np.abs(L - L_med)

    # 2. Детектор крупных круглых и мягких пятен (Difference of Gaussians: 15 vs 91)
    # Игнорирует плавный градиент освещения фотобокса, но ярко подсвечивает замкнутые пятна
    g_small = cv2.GaussianBlur(L, (15, 15), 0)
    g_large = cv2.GaussianBlur(L, (91, 91), 0)
    blob_map = np.abs(g_small - g_large)

    # Пороги чувствительности (на 2-м и следующих проходах чуть ниже для дочистки)
    dust_thresh = 2.0 if pass_idx == 1 else 1.7
    blob_thresh = 1.15 if pass_idx == 1 else 0.95

    # Маска пыли (работает везде вне мыши: dist >= 4 px от защитного буфера)
    dust_bin = np.where((dist_map >= 4) & (dust_map > dust_thresh), 255, 0).astype(np.uint8)

    # Маска мягких пятен (работает на открытом фоне: dist >= 25 px от мыши, чтобы не трогать её тень)
    blob_bin = np.where((dist_map >= 25) & (blob_map > blob_thresh), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(dust_bin, blob_bin)
    combined[dist_map < 4] = 0
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    defects = []
    border_margin = 10

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 2:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        # Отсекаем углы и самую кромку кадра
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        ix, iy = int(cx), int(cy)
        d_here = float(dist_map[iy, ix])

        # В зоне полутени (dist < 60) разрешаем только мелкую пыль (area <= 180)
        if d_here < 60 and area > 180:
            continue
        if area > 25000:
            continue

        pad = 6
        bx1, by1 = max(0, x - pad), max(0, y - pad)
        bx2, by2 = min(w, x + bw + pad), min(h, y + bh + pad)

        local_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
        shifted_cnt = cnt - np.array([bx1, by1])
        cv2.drawContours(local_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)
        local_mask = cv2.dilate(local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        # Чем дальше от мыши — тем выше приоритет
        priority = (1.0 + d_here / 120.0) * math.sqrt(area)
        defects.append({
            "cx": ix,
            "cy": iy,
            "radius": max(int(math.ceil(radius)) + 5, 7),
            "bbox": (bx1, by1, bx2, by2),
            "local_mask": local_mask,
            "area": area,
            "priority": priority
        })

    if not defects:
        return []

    defects.sort(key=lambda d: d["priority"], reverse=True)
    defects = defects[:100]

    ordered = [defects.pop(0)]
    while defects:
        lx, ly = ordered[-1]["cx"], ordered[-1]["cy"]
        nearest = min(range(len(defects)), key=lambda i: (defects[i]["cx"] - lx) ** 2 + (defects[i]["cy"] - ly) ** 2)
        ordered.append(defects.pop(nearest))

    return ordered
