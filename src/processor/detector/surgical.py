import cv2
import numpy as np
import math
from .common import order_nearest_from_largest, get_adaptive_L

def find_surgical_near_device_defects(
    img: np.ndarray,
    device_mask: np.ndarray,
    gamma: float = 0.40,
    visited_mask: np.ndarray | None = None
) -> list[dict]:
    h, w = img.shape[:2]
    L = get_adaptive_L(img, device_mask, gamma)

    not_device = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_device, cv2.DIST_L2, 5)

    near_zone = (dist_map >= 1.0) & (dist_map <= 130.0)
    if not np.any(near_zone):
        return []

    L_u8 = L.astype(np.uint8)
    k_micro = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    micro_detail = cv2.add(
        cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_micro),
        cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_micro)
    ).astype(np.float32)

    L_med_small = cv2.medianBlur(L_u8, 11).astype(np.float32)
    med_diff = np.abs(L - L_med_small)

    surgical_score = np.maximum(micro_detail, med_diff)
    zone_vals = surgical_score[near_zone]
    local_noise = max(0.5, float(np.median(zone_vals) * 1.4826))

    thresh = max(1.35, local_noise * 2.15)
    cand_bin = np.where(near_zone & (surgical_score > thresh), 255, 0).astype(np.uint8)

    if visited_mask is not None:
        cand_bin[visited_mask > 0] = 0

    cand_bin = cv2.morphologyEx(cand_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(cand_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    surgical_items = []
    border_margin = 8
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

    for cnt in contours:
        area = cv2.contourArea(cnt)
        arc_len = cv2.arcLength(cnt, closed=True)
        if area < 1.0 and arc_len < 6.0:
            continue
        if area > 220:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        ix, iy = int(cx), int(cy)

        pad = 10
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

        local_mask = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        local_mask[local_dev > 0] = 0
        if not np.any(local_mask > 0):
            continue

        surgical_items.append({
            "cx": ix,
            "cy": iy,
            "radius": max(int(math.ceil(radius)) + 1, 2),
            "bbox": (bx1, by1, bx2, by2),
            "local_mask": local_mask,
            "area": max(area, arc_len * 0.5),
            "contrast": obj_peak_diff,
            "surgical": True
        })

    return order_nearest_from_largest(surgical_items)[:350]
