import cv2
import numpy as np
import math
from dataclasses import dataclass
from .common import order_nearest_from_largest, is_enclosed_blob, get_adaptive_L

@dataclass
class TaskInstruction:
    cx: int
    cy: int
    radius: int
    brush_radius: int
    entry_angle: float
    axis_angle: float
    is_elongated: bool
    bbox: tuple[int, int, int, int]
    local_mask: np.ndarray
    area: float
    contrast: float
    near_device: bool
    max_attempts: int

def build_cleaning_plan(
    img: np.ndarray,
    device_mask: np.ndarray,
    gamma: float = 0.40,
    pass_idx: int = 1,
    visited_mask: np.ndarray | None = None
) -> list[TaskInstruction]:
    h, w = img.shape[:2]
    L = get_adaptive_L(img, device_mask, gamma)

    not_device = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_device, cv2.DIST_L2, 5)

    L_u8 = L.astype(np.uint8)
    L_med = cv2.medianBlur(L_u8, 17).astype(np.float32)
    med_diff = np.abs(L - L_med)

    k_micro = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    morph_detail = cv2.add(
        cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_micro),
        cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_micro)
    ).astype(np.float32)

    fine_map = np.maximum(med_diff, morph_detail * 0.9)

    # Многомасштабный поиск пятен любого размера (вплоть до пятен больше самой мыши)
    g_base = cv2.GaussianBlur(L, (19, 19), 0)
    g_mid = cv2.GaussianBlur(L, (75, 75), 0)
    g_wide = cv2.GaussianBlur(L, (181, 181), 0)
    blob_map = np.maximum(np.abs(g_base - g_mid), np.abs(g_base - g_wide))

    open_vals = fine_map[dist_map > 80]
    area_noise = max(0.55, float(np.median(open_vals) * 1.4826)) if len(open_vals) > 0 else 0.7

    mult = 1.0 if pass_idx == 1 else 0.85
    dust_thresh = max(1.45, area_noise * 2.2) * mult
    blob_thresh = max(1.15, area_noise * 1.65) * mult

    dust_bin = np.where((dist_map >= 1.0) & (fine_map > dust_thresh), 255, 0).astype(np.uint8)
    blob_bin = np.where((dist_map >= 6.0) & (blob_map > blob_thresh), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(dust_bin, blob_bin)
    combined[dist_map < 1.0] = 0

    if visited_mask is not None:
        combined[visited_mask > 0] = 0

    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_items = []
    border_margin = 10
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Предварительно учитываем и отбираем объекты начиная примерно от 9 пикселей (без верхнего лимита на открытом фоне)
        if area < 8.5:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        ix, iy = int(cx), int(cy)
        d_here = float(dist_map[iy, ix])
        near_dev = d_here < 130.0

        # Определяем форму объекта: точка или вытянутая «сосиска»
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        short_side = max(1.0, min(rw, rh))
        long_side = max(rw, rh)
        aspect_ratio = long_side / short_side
        is_elongated = aspect_ratio >= 2.2

        # Вычисляем угол главной оси вытянутого пятна («сосиски»)
        angle_deg = rect[2]
        if rw < rh:
            angle_deg += 90.0
        axis_angle = math.radians(angle_deg)

        pad = 14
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
        local_bg_noise = max(0.45, float(np.median(np.abs(ring_vals - local_bg_med)) * 1.4826))
        obj_peak_diff = float(np.max(np.abs(local_L[core_mask > 0] - local_bg_med)))

        if obj_peak_diff < (local_bg_noise * 2.0):
            continue

        # Отличаем крупное пятно от плавного градиента тени
        if area >= 55 and not is_enclosed_blob(local_L, core_mask, ring_mask):
            continue

        dil_sz = 5 if near_dev else 7
        local_mask = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz)))
        local_mask[local_dev > 0] = 0
        if not np.any(local_mask > 0):
            continue

        dev_ys, dev_xs = np.where(local_dev > 0)
        if len(dev_xs) > 0:
            local_cx, local_cy = ix - bx1, iy - by1
            away_x = local_cx - float(np.mean(dev_xs))
            away_y = local_cy - float(np.mean(dev_ys))
            entry_angle = math.atan2(away_y, away_x)
        else:
            entry_angle = axis_angle + math.pi / 2.0 if is_elongated else 0.0

        # Кисть не слишком большая, но достаточная для тени и крупных пятен
        spot_r = max(int(math.ceil(radius)) + 2, 4)
        half_thickness = max(3, int(short_side * 0.6))
        if near_dev:
            brush_r = max(3, min(11, half_thickness if is_elongated else int(spot_r * 0.45)))
        else:
            brush_r = max(4, min(14, half_thickness if is_elongated else int(spot_r * 0.40)))

        raw_items.append({
            "cx": ix,
            "cy": iy,
            "radius": spot_r,
            "brush_radius": brush_r,
            "entry_angle": entry_angle,
            "axis_angle": axis_angle,
            "is_elongated": is_elongated,
            "bbox": (bx1, by1, bx2, by2),
            "local_mask": local_mask,
            "area": area,
            "contrast": obj_peak_diff,
            "near_device": near_dev,
            "max_attempts": 4 if (near_dev or area >= 60 or obj_peak_diff > 3.5) else 3
        })

    ordered_dicts = order_nearest_from_largest(raw_items)[:500]

    return [
        TaskInstruction(
            cx=d["cx"],
            cy=d["cy"],
            radius=d["radius"],
            brush_radius=d["brush_radius"],
            entry_angle=d["entry_angle"],
            axis_angle=d["axis_angle"],
            is_elongated=d["is_elongated"],
            bbox=d["bbox"],
            local_mask=d["local_mask"],
            area=d["area"],
            contrast=d["contrast"],
            near_device=d["near_device"],
            max_attempts=d["max_attempts"]
        )
        for d in ordered_dicts
    ]
