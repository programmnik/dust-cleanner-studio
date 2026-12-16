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

    sw, sh = max(64, int(w * 0.25)), max(64, int(h * 0.25))
    L_small = cv2.resize(L, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.uint8)
    dev_small = cv2.resize(device_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    dev_small = cv2.dilate(dev_small, np.ones((5, 5), np.uint8))

    L_bg_only = cv2.inpaint(L_small, dev_small, 5, cv2.INPAINT_TELEA)
    L_smooth_small = cv2.medianBlur(L_bg_only, 35).astype(np.float32)
    L_smooth_small = cv2.GaussianBlur(L_smooth_small, (17, 17), 0)
    L_smooth = cv2.resize(L_smooth_small, (w, h), interpolation=cv2.INTER_LINEAR)

    grad_dev = np.abs(L - L_smooth)
    L_local_25 = cv2.GaussianBlur(L, (25, 25), 0)
    local_spots = np.abs(L - L_local_25)

    L_u8 = L.astype(np.uint8)
    k_tiny = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    tiny_dust = cv2.add(
        cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_tiny),
        cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_tiny)
    ).astype(np.float32)

    open_score = np.maximum(np.maximum(grad_dev * 1.25, local_spots * 1.4), tiny_dust * 1.1)
    shadow_score = np.maximum(local_spots * 1.1, tiny_dust)

    open_thresh = 3.0 if pass_idx == 1 else 2.5
    shadow_thresh = 5.5 if pass_idx == 1 else 4.8

    mask_open = np.where((open_bg_mask > 0) & (open_score > open_thresh), 255, 0).astype(np.uint8)
    mask_shadow = np.where((shadow_mask > 0) & (shadow_score > shadow_thresh), 255, 0).astype(np.uint8)

    combined_mask = cv2.bitwise_or(mask_open, mask_shadow)
    safe_dev_zone = cv2.dilate(device_mask, np.ones((13, 13), np.uint8))
    combined_mask[safe_dev_zone > 0] = 0

    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    defects = []
    border_margin = 6

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 2:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        ix, iy = int(cx), int(cy)
        in_shadow = shadow_mask[iy, ix] > 0

        if (in_shadow and area > 240) or (not in_shadow and area > 18000):
            continue

        # Храним только маленький вырезанный прямоугольник (bbox), а не массив на весь экран (экономит 3.5 ГБ ОЗУ)
        pad = 5
        bx1, by1 = max(0, x - pad), max(0, y - pad)
        bx2, by2 = min(w, x + bw + pad), min(h, y + bh + pad)

        if np.any(safe_dev_zone[by1:by2, bx1:bx2] > 0):
            continue

        local_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
        shifted_cnt = cnt - np.array([bx1, by1])
        cv2.drawContours(local_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)
        local_mask = cv2.dilate(local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        severity = float(np.max(open_score[by1:by2, bx1:bx2][local_mask > 0])) if np.any(local_mask > 0) else 0.0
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
    defects = defects[:120]

    ordered = [defects.pop(0)]
    while defects:
        lx, ly = ordered[-1]["cx"], ordered[-1]["cy"]
        nearest = min(range(len(defects)), key=lambda i: (defects[i]["cx"] - lx) ** 2 + (defects[i]["cy"] - ly) ** 2)
        ordered.append(defects.pop(nearest))

    return ordered
