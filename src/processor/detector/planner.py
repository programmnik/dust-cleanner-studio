import cv2
import numpy as np
import math
from dataclasses import dataclass
from .common import order_nearest_from_largest, compute_lab_anomaly_maps
from .filters import score_candidate_against_shadow_plane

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
    L, A, B, fine_map, stain_map = compute_lab_anomaly_maps(img, device_mask)

    not_device = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_device, cv2.DIST_L2, 5)

    open_vals = fine_map[dist_map > 120]
    area_noise = max(0.85, float(np.median(open_vals) * 1.4826)) if len(open_vals) > 0 else 1.2

    mult = 1.0 if pass_idx == 1 else 0.85
    dust_thresh = max(2.6, area_noise * 2.15) * mult
    stain_thresh = max(2.2, area_noise * 1.80) * mult

    dust_bin = np.where((device_mask == 0) & (fine_map > dust_thresh), 255, 0).astype(np.uint8)
    stain_bin = np.where((device_mask == 0) & (stain_map > stain_thresh), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(dust_bin, stain_bin)
    combined[device_mask > 0] = 0
    if visited_mask is not None:
        combined[visited_mask > 0] = 0

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(combined, connectivity=8)

    valid_lbls = []
    if num_labels > 1:
        areas_all = stats[1:, cv2.CC_STAT_AREA]
        valid_indices = np.where((areas_all >= 1.5) & (areas_all <= 60000))[0] + 1
        if len(valid_indices) > 3000:
            order_by_area = np.argsort(areas_all[valid_indices - 1])[::-1][:3000]
            valid_indices = valid_indices[order_by_area]
        valid_lbls = valid_indices.tolist()

    st = {"raw_components": max(0, num_labels - 1), "candidates": len(valid_lbls), "drop_plane": 0, "accepted_near": 0, "accepted_bg": 0}
    raw_items = []
    border_margin = 20

    for lbl in valid_lbls:
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        x, y, bw, bh = int(stats[lbl, cv2.CC_STAT_LEFT]), int(stats[lbl, cv2.CC_STAT_TOP]), int(stats[lbl, cv2.CC_STAT_WIDTH]), int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue

        ix = min(w - 1, max(0, int(round(centroids[lbl][0]))))
        iy = min(h - 1, max(0, int(round(centroids[lbl][1]))))
        near_dev = float(dist_map[iy, ix]) < 150.0

        # Для крупных пятен делаем широкое кольцо проверки (до 35 px), чтобы оно не тонуло внутри самой жёлтой полосы
        ring_sz = 35 if area >= 800 else 19
        pad = ring_sz // 2 + 6
        bx1, by1, bx2, by2 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        core_mask = np.where(labels[by1:by2, bx1:bx2] == lbl, 255, 0).astype(np.uint8)
        local_dev = device_mask[by1:by2, bx1:bx2]

        ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_sz, ring_sz))
        ring_mask = cv2.bitwise_and(cv2.dilate(core_mask, ring_k), cv2.bitwise_not(core_mask))
        ring_mask = cv2.bitwise_and(ring_mask, cv2.bitwise_not(local_dev))

        passed, z_score = score_candidate_against_shadow_plane(
            L[by1:by2, bx1:bx2], A[by1:by2, bx1:bx2], B[by1:by2, bx1:bx2], core_mask, ring_mask
        )
        if not passed:
            st["drop_plane"] += 1
            continue

        cnts, _ = cv2.findContours(core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            (rw, rh), ang = cv2.minAreaRect(cnts[0])[1], cv2.minAreaRect(cnts[0])[2]
            short_s, long_s = max(1.0, min(rw, rh)), max(rw, rh)
            is_elong = (long_s / short_s) >= 2.2
            axis_ang = math.radians(ang + (90.0 if rw < rh else 0.0))
            radius = max(long_s * 0.5, 2.0)
        else:
            short_s, is_elong, axis_ang, radius = 1.0, False, 0.0, 2.0

        dil_sz = 3 if near_dev else 7
        local_mask = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz)))
        local_mask[local_dev > 0] = 0
        if not np.any(local_mask > 0):
            continue

        st["accepted_near" if near_dev else "accepted_bg"] += 1
        dev_ys, dev_xs = np.where(local_dev > 0)
        entry_ang = math.atan2((iy - by1) - float(np.mean(dev_ys)), (ix - bx1) - float(np.mean(dev_xs))) if len(dev_xs) > 0 else (axis_ang + 1.57 if is_elong else 0.0)
        spot_r = max(int(math.ceil(radius)) + 2, 3)
        brush_r = max(2, min(9 if near_dev else 16, max(2, int(short_s * 0.6)) if is_elong else int(spot_r * 0.45)))

        raw_items.append({
            "cx": ix, "cy": iy, "radius": spot_r, "brush_radius": brush_r, "entry_angle": entry_ang,
            "axis_angle": axis_ang, "is_elongated": is_elong, "bbox": (bx1, by1, bx2, by2),
            "local_mask": local_mask, "area": area, "contrast": z_score, "near_device": near_dev,
            "max_attempts": 5 if (near_dev or area >= 40) else 3
        })

    if debug_stats is not None:
        debug_stats.update(st)
        debug_stats["raw_combined_mask"] = combined

    return [TaskInstruction(**d) for d in order_nearest_from_largest(raw_items)[:2000]]
