import cv2
import numpy as np
import math
from .common import order_nearest_from_largest, is_enclosed_blob, get_adaptive_L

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
    L = get_adaptive_L(img, device_mask, gamma)

    not_device = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_device, cv2.DIST_L2, 5)

    L_u8 = L.astype(np.uint8)
    L_med = cv2.medianBlur(L_u8, 15).astype(np.float32)
    med_diff = np.abs(L - L_med)

    k_crumb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    morph_crumb = cv2.add(
        cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_crumb),
        cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_crumb)
    ).astype(np.float32)

    residual_fine = np.maximum(med_diff, morph_crumb * 0.9)

    open_vals = residual_fine[dist_map > 120]
    area_noise = float(np.median(open_vals) * 1.4826) if len(open_vals) > 0 else 0.7
    area_noise = max(area_noise, 0.55)

    g_base = cv2.GaussianBlur(L, (19, 19), 0)
    g_mid = cv2.GaussianBlur(L, (71, 71), 0)
    g_wide = cv2.GaussianBlur(L, (151, 151), 0)
    blob_map = np.maximum(np.abs(g_base - g_mid), np.abs(g_base - g_wide))

    mult = 1.0 if pass_idx == 1 else 0.85
    dust_thresh = max(1.45, area_noise * 2.25) * mult
    blob_thresh = max(1.15, area_noise * 1.65) * mult

    dust_bin = np.where((dist_map >= 120) & (residual_fine > dust_thresh), 255, 0).astype(np.uint8)
    blob_bin = np.where((dist_map >= 120) & (blob_map > blob_thresh), 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(dust_bin, blob_bin)
    combined[dist_map < 120] = 0

    if visited_mask is not None:
        combined[visited_mask > 0] = 0

    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    large_spots = []
    medium_dust = []
    border_margin = 10
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

    for cnt in contours:
        pixel_count = cv2.contourArea(cnt)
        if pixel_count < 1.5 or pixel_count > 45000:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        ix, iy = int(cx), int(cy)

        pad = 12
        bx1, by1 = max(0, x - pad), max(0, y - pad)
        bx2, by2 = min(w, x + bw + pad), min(h, y + bh + pad)

        core_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
        shifted_cnt = cnt - np.array([bx1, by1])
        cv2.drawContours(core_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)
        if not np.any(core_mask > 0):
            continue

        local_L = L[by1:by2, bx1:bx2]
        ring_mask = cv2.bitwise_and(cv2.dilate(core_mask, ring_kernel), cv2.bitwise_not(core_mask))
        if not np.any(ring_mask > 0):
            continue

        ring_vals = local_L[ring_mask > 0]
        local_bg_med = float(np.median(ring_vals))
        local_bg_noise = max(0.5, float(np.median(np.abs(ring_vals - local_bg_med)) * 1.4826))
        obj_peak_diff = float(np.max(np.abs(local_L[core_mask > 0] - local_bg_med)))

        if obj_peak_diff < (local_bg_noise * 2.1):
            continue

        if pixel_count >= 50 and not is_enclosed_blob(local_L, core_mask, ring_mask):
            continue

        local_mask = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        item = {
            "cx": ix,
            "cy": iy,
            "radius": max(int(math.ceil(radius)) + 3, 4),
            "bbox": (bx1, by1, bx2, by2),
            "local_mask": local_mask,
            "area": pixel_count,
            "contrast": obj_peak_diff,
            "surgical": False
        }

        if pixel_count >= 75:
            large_spots.append(item)
        else:
            medium_dust.append(item)

    return (order_nearest_from_largest(large_spots) + order_nearest_from_largest(medium_dust))[:500]
