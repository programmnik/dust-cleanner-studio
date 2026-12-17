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

    sw, sh = max(64, w // 4), max(64, h // 4)
    L_small = cv2.resize(L, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.uint8)
    dev_small = cv2.resize(device_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    L_inpainted_small = cv2.inpaint(L_small, dev_small, 3, cv2.INPAINT_TELEA)
    L_smooth_bg = cv2.resize(L_inpainted_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    L_clean_bg = np.where(device_mask > 0, L_smooth_bg, L)

    L_u8 = L_clean_bg.astype(np.uint8)
    L_med_small = cv2.medianBlur(L_u8, 9).astype(np.float32)
    L_med_mid = cv2.medianBlur(L_u8, 19).astype(np.float32)
    med_diff = np.maximum(np.abs(L_clean_bg - L_med_small), np.abs(L_clean_bg - L_med_mid))

    k_micro = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    morph_detail = cv2.add(
        cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_micro),
        cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_micro)
    ).astype(np.float32)

    fine_map = np.maximum(med_diff, morph_detail)

    g_base = cv2.GaussianBlur(L_clean_bg, (13, 13), 0)
    g_mid = cv2.GaussianBlur(L_clean_bg, (45, 45), 0)
    g_large = cv2.GaussianBlur(L_clean_bg, (95, 95), 0)
    blob_map = np.maximum(np.abs(g_base - g_mid), np.abs(g_base - g_large))

    open_vals = fine_map[dist_map > 50]
    area_noise = max(0.35, float(np.median(open_vals) * 1.4826)) if len(open_vals) > 0 else 0.50

    mult = 1.0 if pass_idx == 1 else 0.80
    dust_thresh = max(0.85, area_noise * 1.40) * mult
    blob_thresh = max(0.75, area_noise * 1.25) * mult

    dust_bin = np.where((dist_map >= 1.0) & (fine_map > dust_thresh), 255, 0).astype(np.uint8)
    blob_bin = np.where((dist_map >= 1.0) & (blob_map > blob_thresh), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(dust_bin, blob_bin)
    combined[dist_map < 1.0] = 0

    if visited_mask is not None:
        combined[visited_mask > 0] = 0

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(combined, connectivity=8)

    st = {
        "image_size": f"{w}x{h}",
        "device_mask_percent": round(float(np.mean(device_mask > 0) * 100), 2),
        "area_noise_mad": round(area_noise, 3),
        "dust_thresh": round(dust_thresh, 3),
        "blob_thresh": round(blob_thresh, 3),
        "raw_components_total": max(0, num_labels - 1),
        "drop_area_too_small_or_big": 0,
        "drop_border_margin": 0,
        "drop_empty_ring": 0,
        "drop_low_ring_contrast": 0,
        "drop_not_enclosed_blob": 0,
        "drop_masked_by_device": 0,
        "accepted_near_device": 0,
        "accepted_open_bg": 0,
    }

    raw_items = []
    border_margin = 6
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < 1.0 or area > 35000:
            st["drop_area_too_small_or_big"] += 1
            continue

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
        near_dev = d_here < 140.0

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
            st["drop_empty_ring"] += 1
            continue

        ring_vals = local_L[ring_mask > 0]
        local_bg_med = float(np.median(ring_vals))
        local_bg_noise = max(0.35, float(np.median(np.abs(ring_vals - local_bg_med)) * 1.4826))
        obj_peak_diff = float(np.max(np.abs(local_L[core_mask > 0] - local_bg_med)))

        if obj_peak_diff < (local_bg_noise * 1.20):
            st["drop_low_ring_contrast"] += 1
            continue

        if area >= 180 and not near_dev and not is_enclosed_blob(local_L, core_mask, ring_mask):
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
            short_side = 1.0
            is_elongated = False
            axis_angle = 0.0
            radius = 2.0

        dil_sz = 5 if near_dev else 7
        local_mask = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz)))
        local_mask[local_dev > 0] = 0
        if not np.any(local_mask > 0):
            st["drop_masked_by_device"] += 1
            continue

        if near_dev:
            st["accepted_near_device"] += 1
        else:
            st["accepted_open_bg"] += 1

        dev_ys, dev_xs = np.where(local_dev > 0)
        if len(dev_xs) > 0:
            local_cx, local_cy = ix - bx1, iy - by1
            away_x = local_cx - float(np.mean(dev_xs))
            away_y = local_cy - float(np.mean(dev_ys))
            entry_angle = math.atan2(away_y, away_x)
        else:
            entry_angle = axis_angle + math.pi / 2.0 if is_elongated else 0.0

        spot_r = max(int(math.ceil(radius)) + 2, 3)
        half_thickness = max(2, int(short_side * 0.6))
        if near_dev:
            brush_r = max(2, min(10, half_thickness if is_elongated else int(spot_r * 0.5)))
        else:
            brush_r = max(3, min(14, half_thickness if is_elongated else int(spot_r * 0.45)))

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
            "max_attempts": 6 if (near_dev or area >= 40 or obj_peak_diff > 2.5) else 4
        })

    if debug_stats is not None:
        debug_stats.update(st)
        debug_stats["raw_combined_mask"] = combined

    ordered_dicts = order_nearest_from_largest(raw_items)[:5000]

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
