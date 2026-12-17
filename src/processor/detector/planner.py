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
    visited_mask: np.ndarray | None = None,
    debug_stats: dict | None = None
) -> list[TaskInstruction]:
    h, w = img.shape[:2]
    L = get_adaptive_L(img, device_mask, gamma)

    not_device = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_device, cv2.DIST_L2, 5)

    # 1. Точечный детектор пыли и крошек (работает на оригинальном L без искажения от inpaint)
    L_u8 = L.astype(np.uint8)
    L_med_mid = cv2.medianBlur(L_u8, 17).astype(np.float32)
    med_diff = np.abs(L - L_med_mid)

    k_micro = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    morph_detail = cv2.add(
        cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_micro),
        cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_micro)
    ).astype(np.float32)

    fine_map = np.maximum(med_diff, morph_detail)

    # 2. Детектор широких пятен — строим нормированным размытием ТОЛЬКО по пикселям фона
    # и включаем ТОЛЬКО на открытом фоне (dist >= 160 px), чтобы НИКОГДА не цеплять тень вдоль мыши!
    valid_bg = (device_mask == 0).astype(np.float32)
    g_base = cv2.GaussianBlur(L * valid_bg, (15, 15), 0) / (cv2.GaussianBlur(valid_bg, (15, 15), 0) + 1e-5)
    g_mid = cv2.GaussianBlur(L * valid_bg, (55, 55), 0) / (cv2.GaussianBlur(valid_bg, (55, 55), 0) + 1e-5)
    g_large = cv2.GaussianBlur(L * valid_bg, (105, 105), 0) / (cv2.GaussianBlur(valid_bg, (105, 105), 0) + 1e-5)
    blob_map = np.maximum(np.abs(g_base - g_mid), np.abs(g_base - g_large))

    open_vals = fine_map[dist_map > 160]
    area_noise = max(1.0, float(np.median(open_vals) * 1.4826)) if len(open_vals) > 0 else 1.5

    mult = 1.0 if pass_idx == 1 else 0.85
    dust_thresh = max(3.6, area_noise * 2.55) * mult
    blob_thresh = max(2.8, area_noise * 2.05) * mult

    # Пыль и крошки ищем везде от 2 px от маски мыши
    local_thresh = np.where(dist_map < 160.0, dust_thresh * 1.55, dust_thresh)
    dust_bin = np.where((dist_map >= 2.0) & (fine_map > local_thresh), 255, 0).astype(np.uint8)
    # Крупные мягкие пятна — строго дальше 160 px от мыши (вне зоны тени!)
    blob_bin = np.where((dist_map >= 160.0) & (blob_map > blob_thresh), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(dust_bin, blob_bin)
    combined[dist_map < 2.0] = 0

    if visited_mask is not None:
        combined[visited_mask > 0] = 0

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(combined, connectivity=8)

    valid_lbls = []
    if num_labels > 1:
        areas_all = stats[1:, cv2.CC_STAT_AREA]
        valid_indices = np.where((areas_all >= 2.5) & (areas_all <= 25000))[0] + 1
        if len(valid_indices) > 2500:
            order_by_area = np.argsort(areas_all[valid_indices - 1])[::-1][:2500]
            valid_indices = valid_indices[order_by_area]
        valid_lbls = valid_indices.tolist()

    st = {
        "image_size": f"{w}x{h}",
        "device_mask_percent": round(float(np.mean(device_mask > 0) * 100), 2),
        "area_noise_mad": round(area_noise, 3),
        "dust_thresh": round(dust_thresh, 3),
        "blob_thresh": round(blob_thresh, 3),
        "raw_components_total": max(0, num_labels - 1),
        "candidates_after_area_filter": len(valid_lbls),
        "drop_border_margin": 0,
        "drop_shadow_size_limit": 0,
        "drop_low_ring_contrast": 0,
        "drop_not_enclosed_blob": 0,
        "accepted_near_device": 0,
        "accepted_open_bg": 0,
    }

    raw_items = []
    border_margin = 8
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    for lbl in valid_lbls:
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            st["drop_border_margin"] += 1
            continue

        ix, iy = int(round(centroids[lbl][0])), int(round(centroids[lbl][1]))
        ix = min(w - 1, max(0, ix))
        iy = min(h - 1, max(0, iy))
        d_here = float(dist_map[iy, ix])
        near_dev = d_here < 160.0

        # В зоне тени (до 160 px от корпуса) разрешаем только крошки и волоски (<= 180 px),
        # чтобы не затирать саму тень под корпусом
        if near_dev and area > 180:
            st["drop_shadow_size_limit"] += 1
            continue

        pad = 12
        bx1, by1 = max(0, x - pad), max(0, y - pad)
        bx2, by2 = min(w, x + bw + pad), min(h, y + bh + pad)

        core_mask = np.where(labels[by1:by2, bx1:bx2] == lbl, 255, 0).astype(np.uint8)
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
        local_bg_noise = max(1.0, float(np.median(np.abs(ring_vals - local_bg_med)) * 1.4826))
        obj_peak_diff = float(np.max(np.abs(local_L[core_mask > 0] - local_bg_med)))

        if obj_peak_diff < (local_bg_noise * 1.85):
            st["drop_low_ring_contrast"] += 1
            continue

        if area >= 150 and not near_dev and not is_enclosed_blob(local_L, core_mask, ring_mask):
            st["drop_not_enclosed_blob"] += 1
            continue

        cnts, _ = cv2.findContours(core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            rect = cv2.minAreaRect(cnts[0])
            rw, rh = rect[1]
            short_side = max(1.0, min(rw, rh))
            long_side = max(rw, rh)
            is_elongated = (long_side / short_side) >= 2.2
            angle_deg = rect[2] + (90.0 if rw < rh else 0.0)
            axis_angle = math.radians(angle_deg)
            radius = max(long_side * 0.5, 2.0)
        else:
            short_side, is_elongated, axis_angle, radius = 1.0, False, 0.0, 2.0

        dil_sz = 5 if near_dev else 7
        local_mask = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz)))
        local_mask[local_dev > 0] = 0
        if not np.any(local_mask > 0):
            continue

        if near_dev:
            st["accepted_near_device"] += 1
        else:
            st["accepted_open_bg"] += 1

        dev_ys, dev_xs = np.where(local_dev > 0)
        if len(dev_xs) > 0:
            away_x = (ix - bx1) - float(np.mean(dev_xs))
            away_y = (iy - by1) - float(np.mean(dev_ys))
            entry_angle = math.atan2(away_y, away_x)
        else:
            entry_angle = axis_angle + math.pi / 2.0 if is_elongated else 0.0

        spot_r = max(int(math.ceil(radius)) + 2, 3)
        half_thickness = max(2, int(short_side * 0.6))
        brush_r = max(2, min(10 if near_dev else 14, half_thickness if is_elongated else int(spot_r * 0.45)))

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
            "max_attempts": 5 if (near_dev or area >= 40) else 3
        })

    if debug_stats is not None:
        debug_stats.update(st)
        debug_stats["raw_combined_mask"] = combined

    ordered_dicts = order_nearest_from_largest(raw_items)[:1500]

    return [
        TaskInstruction(
            cx=d["cx"], cy=d["cy"], radius=d["radius"], brush_radius=d["brush_radius"],
            entry_angle=d["entry_angle"], axis_angle=d["axis_angle"], is_elongated=d["is_elongated"],
            bbox=d["bbox"], local_mask=d["local_mask"], area=d["area"], contrast=d["contrast"],
            near_device=d["near_device"], max_attempts=d["max_attempts"]
        )
        for d in ordered_dicts
    ]
