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

    # 1. Карта расстояний от мыши (в пикселях): чем дальше от мыши, тем выше уверенность, что это фон
    not_device = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_device, cv2.DIST_L2, 5)

    # 2. Определяем направление падения тени (в какую сторону от центра масс мыши фон темнее)
    ys_dev, xs_dev = np.where(device_mask > 0)
    if len(xs_dev) > 0:
        cx_dev, cy_dev = float(np.mean(xs_dev)), float(np.mean(ys_dev))
        ring_zone = (dist_map > 15) & (dist_map < 95)
        if np.any(ring_zone):
            ry, rx = np.where(ring_zone)
            weights = np.maximum(0.0, np.median(L[ring_zone]) - L[ring_zone])
            if np.sum(weights) > 0:
                sh_dx = float(np.average(rx - cx_dev, weights=weights))
                sh_dy = float(np.average(ry - cy_dev, weights=weights))
                norm = math.hypot(sh_dx, sh_dy) + 1e-5
                sh_dx, sh_dy = sh_dx / norm, sh_dy / norm
            else:
                sh_dx, sh_dy = 0.0, 1.0
        else:
            cx_dev, cy_dev, sh_dx, sh_dy = w / 2.0, h / 2.0, 0.0, 1.0
    else:
        cx_dev, cy_dev, sh_dx, sh_dy = w / 2.0, h / 2.0, 0.0, 1.0

    # Косинус угла направления от мыши к каждому пикселю (cos > 0.2 означает сторону, куда падает тень)
    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
    vec_x, vec_y = grid_x - cx_dev, grid_y - cy_dev
    vec_len = np.hypot(vec_x, vec_y) + 1e-5
    cos_shadow = (vec_x * sh_dx + vec_y * sh_dy) / vec_len
    is_shadow_side = (cos_shadow > 0.15) & (dist_map < 130)

    # 3. Нормированное сглаживание ТОЛЬКО по пикселям фона (без влияния пикселей мыши!)
    valid_bg = (device_mask == 0).astype(np.float32)
    sw, sh = max(64, int(w * 0.25)), max(64, int(h * 0.25))
    L_masked_small = cv2.resize(L * valid_bg, (sw, sh), interpolation=cv2.INTER_AREA)
    W_small = cv2.resize(valid_bg, (sw, sh), interpolation=cv2.INTER_AREA)

    L_blur = cv2.GaussianBlur(L_masked_small, (31, 31), 0)
    W_blur = cv2.GaussianBlur(W_small, (31, 31), 0) + 1e-5
    L_smooth = cv2.resize(L_blur / W_blur, (w, h), interpolation=cv2.INTER_LINEAR)

    # Широкие и средние пятна относительно плавного градиента
    broad_spots = np.abs(L - L_smooth)
    mid_spots = np.abs(L - cv2.GaussianBlur(L, (29, 29), 0))

    # Мелкая пыль и волоски
    L_u8 = L.astype(np.uint8)
    k_tiny = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    tiny_dust = cv2.add(
        cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_tiny),
        cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_tiny)
    ).astype(np.float32)

    # 4. Правила по зонам:
    # - Вплотную к мыши (dist < 22 px): только контрастная пыль (исключаем ложный ход по контуру мыши)
    # - В секторе падения тени (is_shadow_side): пыль и мелкие пятнышки
    # - На открытом фоне (вдали от мыши или с освещенной стороны): агрессивно чистим любые пятна и пыль
    far_open_bg = (dist_map >= 22) & (~is_shadow_side)

    score_map = np.zeros_like(L)
    # Вплотную к мыши — только резкая пыль
    near_edge = (dist_map >= 8) & (dist_map < 22)
    score_map[near_edge] = tiny_dust[near_edge] * 0.85

    # В секторе тени — пыль + аккуратно средние пятна
    score_map[is_shadow_side & (dist_map >= 22)] = np.maximum(
        tiny_dust[is_shadow_side & (dist_map >= 22)],
        mid_spots[is_shadow_side & (dist_map >= 22)] * 0.9
    )

    # На чистом фоне — полная уверенность: ловим и пыль, и широкие размытые пятна
    score_map[far_open_bg] = np.maximum(
        np.maximum(broad_spots[far_open_bg] * 1.35, mid_spots[far_open_bg] * 1.45),
        tiny_dust[far_open_bg] * 1.2
    )

    thresh_val = 3.2 if pass_idx == 1 else 2.7
    combined_mask = np.where(score_map > thresh_val, 255, 0).astype(np.uint8)
    combined_mask[dist_map < 8] = 0

    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    defects = []
    border_margin = 8

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 2:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        ix, iy = int(cx), int(cy)
        d_here = float(dist_map[iy, ix])

        # В секторе тени ограничиваем размер пятна, вдали от мыши разрешаем крупные пятна
        if is_shadow_side[iy, ix] and area > 260:
            continue
        if area > 20000:
            continue

        pad = 5
        bx1, by1 = max(0, x - pad), max(0, y - pad)
        bx2, by2 = min(w, x + bw + pad), min(h, y + bh + pad)

        local_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
        shifted_cnt = cnt - np.array([bx1, by1])
        cv2.drawContours(local_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)
        local_mask = cv2.dilate(local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        # Приоритет отдаем объектам дальше от мыши и более заметным пятнам
        dist_weight = min(2.5, 0.7 + d_here / 150.0)
        severity = float(np.max(score_map[by1:by2, bx1:bx2][local_mask > 0])) * dist_weight

        defects.append({
            "cx": ix,
            "cy": iy,
            "radius": max(int(math.ceil(radius)) + 4, 6),
            "bbox": (bx1, by1, bx2, by2),
            "local_mask": local_mask,
            "area": area,
            "severity": severity
        })

    if not defects:
        return []

    defects.sort(key=lambda d: d["severity"] * math.sqrt(d["area"]), reverse=True)
    defects = defects[:90]

    ordered = [defects.pop(0)]
    while defects:
        lx, ly = ordered[-1]["cx"], ordered[-1]["cy"]
        nearest = min(range(len(defects)), key=lambda i: (defects[i]["cx"] - lx) ** 2 + (defects[i]["cy"] - ly) ** 2)
        ordered.append(defects.pop(nearest))

    return ordered
