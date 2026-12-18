import cv2
import numpy as np
from dataclasses import dataclass
from .common import order_nearest_from_largest, compute_lab_anomaly_maps
from .shadow_detector import detect_shadow_transition_blobs
from .blob_detector import detect_broad_stains
from .filters import check_topological_enclosure_and_contrast
from .geometry import build_spot_geometry

@dataclass
class TaskInstruction:
    cx: int; cy: int; radius: int; brush_radius: int; entry_angle: float; axis_angle: float
    is_elongated: bool; bbox: tuple[int, int, int, int]; local_mask: np.ndarray
    area: float; contrast: float; near_device: bool; max_attempts: int
    defect_type: str = "dust"

def build_cleaning_plan(
    img: np.ndarray, device_mask: np.ndarray, gamma: float = 0.40,
    pass_idx: int = 1, visited_mask: np.ndarray | None = None, debug_stats: dict | None = None,
    dust_sens: int = 55, color_sens: int = 68, shadow_width_px: int = 150, max_shadow_spot: int = 3500,
    dust_min_area: int = 10, broad_scale_px: int = 121, broad_max_area: int = 160000,
    shadow_sens: int = 65, plane_z_min: int = 145
) -> list[TaskInstruction]:
    h, w = img.shape[:2]
    L_c, A_c, B_c, L, A, B, fine_map, _, _, dist_map = compute_lab_anomaly_maps(img, device_mask, shadow_width_px)
    far = dist_map > max(80, shadow_width_px)

    d_sc = max(0.55, 2.25 - (dust_sens / 100.0) * 1.55)
    l_noise = max(1.2, float(np.median(fine_map[far]) * 1.4826)) if np.any(far) else 1.5
    dust_th = max(5.2, min(18.0, l_noise * 3.15) * d_sc) * (1.0 if pass_idx == 1 else 0.88)

    c_sh, g_sh = detect_shadow_transition_blobs(L_c, A_c, B_c, device_mask, dist_map, shadow_width_px, shadow_sens, color_sens)
    br_bin = detect_broad_stains(L_c, A_c, B_c, device_mask, dist_map, shadow_width_px, dust_sens, color_sens, broad_scale_px)
    du_bin = np.where((device_mask == 0) & (dist_map >= 22.0) & (fine_map > dust_th), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(cv2.bitwise_or(c_sh, br_bin), cv2.bitwise_or(g_sh, du_bin))
    combined[device_mask > 0] = 0
    if visited_mask is not None:
        combined[visited_mask > 0] = 0

    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(combined, connectivity=8)
    valid_lbls = []
    if num_l > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        idx = np.where((areas >= float(dust_min_area)) & (areas <= float(broad_max_area)))[0] + 1
        valid_lbls = (idx[np.argsort(areas[idx - 1])[::-1][:2000]] if len(idx) > 2000 else idx).tolist()

    raw_items, min_z = [], max(1.05, float(plane_z_min) / 100.0)
    for lbl in valid_lbls:
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        x, y, bw, bh = int(stats[lbl, 0]), int(stats[lbl, 1]), int(stats[lbl, 2]), int(stats[lbl, 3])
        if x <= 20 or y <= 20 or (x + bw) >= (w - 20) or (y + bh) >= (h - 20):
            continue
        ix, iy = min(w - 1, max(0, int(round(centroids[lbl][0])))), min(h - 1, max(0, int(round(centroids[lbl][1]))))
        near_dev = float(dist_map[iy, ix]) < float(shadow_width_px)
        is_color = bool(np.any(c_sh[y:y+bh, x:x+bw] > 0))
        if near_dev and not is_color and area > max_shadow_spot:
            continue

        ring_sz = max(19, min(85, int(max(bw, bh) * 0.35)))
        pad = ring_sz // 2 + 8
        bx1, by1, bx2, by2 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        core = np.where(labels[by1:by2, bx1:bx2] == lbl, 255, 0).astype(np.uint8)
        ldev = device_mask[by1:by2, bx1:bx2]

        passed, z_sc, solid_core = check_topological_enclosure_and_contrast(L[by1:by2, bx1:bx2], A[by1:by2, bx1:bx2], B[by1:by2, bx1:bx2], core, ldev, ring_sz, 1.15 if is_color else min_z)
        if not passed:
            continue

        geom = build_spot_geometry(solid_core, ldev, ix, iy, bx1, by1, near_dev)
        if geom is None:
            continue
        l_mask, spot_r, brush_r, e_ang, axis_ang, is_elong = geom
        if near_dev and not is_color and is_elong:
            continue
        dtype = "color_stain" if is_color else ("gray_stain" if area >= 45.0 and not is_elong else "dust")
        raw_items.append({"cx": ix, "cy": iy, "radius": spot_r, "brush_radius": brush_r, "entry_angle": e_ang, "axis_angle": axis_ang, "is_elongated": is_elong, "bbox": (bx1, by1, bx2, by2), "local_mask": l_mask, "area": float(np.sum(solid_core > 0)), "contrast": z_sc, "near_device": near_dev, "max_attempts": 4 if (near_dev or dtype != "dust") else 2, "defect_type": dtype})

    if debug_stats is not None:
        debug_stats.update({"candidates": len(valid_lbls), "accepted": len(raw_items), "dust_thresh": round(dust_th, 2)})
        debug_stats["raw_combined_mask"] = combined
    return [TaskInstruction(**d) for d in order_nearest_from_largest(raw_items)[:2000]]
