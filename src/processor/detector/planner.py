import cv2
import numpy as np
import math
from dataclasses import dataclass
from .common import order_nearest_from_largest, compute_lab_anomaly_maps
from .shadow_detector import detect_shadow_transition_blobs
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
    img: np.ndarray, device_mask: np.ndarray, gamma: float = 0.40,
    pass_idx: int = 1, visited_mask: np.ndarray | None = None, debug_stats: dict | None = None,
    dust_sens: int = 55, color_sens: int = 68, shadow_width_px: int = 150, max_shadow_spot: int = 3500
) -> list[TaskInstruction]:
    h, w = img.shape[:2]
    L_c, A_c, B_c, L, A, B, fine_map, color_stain, luma_stain, dist_map = compute_lab_anomaly_maps(img, device_mask, shadow_width_px)
    far = dist_map > max(80, shadow_width_px)

    d_sc = max(0.55, 2.25 - (dust_sens / 100.0) * 1.55)
    c_sc = max(0.55, 2.35 - (color_sens / 100.0) * 1.65)
    l_noise = max(1.2, float(np.median(fine_map[far]) * 1.4826)) if np.any(far) else 1.5
    c_noise = max(1.1, float(np.median(color_stain[far]) * 1.4826)) if np.any(far) else 1.3

    mult = 1.0 if pass_idx == 1 else 0.88
    dust_th = max(4.2, l_noise * 2.85 * d_sc) * mult
    color_th = max(3.2, c_noise * 2.80 * c_sc) * mult
    luma_th = max(4.5, l_noise * 3.00 * d_sc) * mult

    # 1. Отдельный локальный детектор переходов в тени возле мыши
    shadow_bin = detect_shadow_transition_blobs(L_c, A_c, B_c, device_mask, dist_map, shadow_width_px, max(dust_sens, color_sens))
    # 2. Детектор пыли, цветных пятен и разводов на открытом фоне
    dust_bin = np.where((device_mask == 0) & (fine_map > dust_th), 255, 0).astype(np.uint8)
    color_bin = np.where(far & (color_stain > color_th), 255, 0).astype(np.uint8)
    luma_bin = np.where(far & (luma_stain > luma_th), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(shadow_bin, cv2.bitwise_or(dust_bin, cv2.bitwise_or(color_bin, luma_bin)))
    combined[device_mask > 0] = 0
    if visited_mask is not None:
        combined[visited_mask > 0] = 0

    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(combined, connectivity=8)
    valid_lbls = []
    if num_l > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        idx = np.where((areas >= 3.0) & (areas <= 65000))[0] + 1
        if len(idx) > 2000:
            idx = idx[np.argsort(areas[idx - 1])[::-1][:2000]]
        valid_lbls = idx.tolist()

    raw_items = []
    min_z = max(1.35, 2.35 - (max(dust_sens, color_sens) / 100.0) * 0.90)
    for lbl in valid_lbls:
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        x, y, bw, bh = int(stats[lbl, 0]), int(stats[lbl, 1]), int(stats[lbl, 2]), int(stats[lbl, 3])
        if x <= 20 or y <= 20 or (x + bw) >= (w - 20) or (y + bh) >= (h - 20):
            continue
        ix, iy = min(w - 1, max(0, int(round(centroids[lbl][0])))), min(h - 1, max(0, int(round(centroids[lbl][1]))))
        near_dev = float(dist_map[iy, ix]) < float(shadow_width_px)
        if near_dev and area > max_shadow_spot:
            continue

        ring_sz = 39 if area >= 800 else 19
        pad = ring_sz // 2 + 6
        bx1, by1, bx2, by2 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        core = np.where(labels[by1:by2, bx1:bx2] == lbl, 255, 0).astype(np.uint8)
        ldev = device_mask[by1:by2, bx1:bx2]
        ring = cv2.bitwise_and(cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_sz, ring_sz))), cv2.bitwise_not(core))
        ring = cv2.bitwise_and(ring, cv2.bitwise_not(ldev))

        passed, z_sc = score_candidate_against_shadow_plane(L[by1:by2, bx1:bx2], A[by1:by2, bx1:bx2], B[by1:by2, bx1:bx2], core, ring, min_z)
        if not passed:
            continue

        cnts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (rw, rh), ang = (cv2.minAreaRect(cnts[0])[1], cv2.minAreaRect(cnts[0])[2]) if cnts else ((1.0, 1.0), 0.0)
        short_s, long_s = max(1.0, min(rw, rh)), max(rw, rh)
        is_elong = (long_s / short_s) >= 2.2
        axis_ang = math.radians(ang + (90.0 if rw < rh else 0.0))
        l_mask = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 if near_dev else 7, 3 if near_dev else 7)))
        l_mask[ldev > 0] = 0
        if not np.any(l_mask > 0):
            continue

        dys, dxs = np.where(ldev > 0)
        e_ang = math.atan2((iy - by1) - float(np.mean(dys)), (ix - bx1) - float(np.mean(dxs))) if len(dxs) > 0 else (axis_ang + 1.57 if is_elong else 0.0)
        spot_r = max(int(math.ceil(max(long_s * 0.5, 2.0))) + 2, 3)
        brush_r = max(2, min(9 if near_dev else 16, max(2, int(short_s * 0.6)) if is_elong else int(spot_r * 0.45)))
        raw_items.append({"cx": ix, "cy": iy, "radius": spot_r, "brush_radius": brush_r, "entry_angle": e_ang, "axis_angle": axis_ang, "is_elongated": is_elong, "bbox": (bx1, by1, bx2, by2), "local_mask": l_mask, "area": area, "contrast": z_sc, "near_device": near_dev, "max_attempts": 5 if (near_dev or area >= 40) else 3})

    if debug_stats is not None:
        debug_stats.update({"candidates": len(valid_lbls), "accepted": len(raw_items), "dust_thresh": round(dust_th, 2), "color_thresh": round(color_th, 2)})
        debug_stats["raw_combined_mask"] = combined
    return [TaskInstruction(**d) for d in order_nearest_from_largest(raw_items)[:2000]]
