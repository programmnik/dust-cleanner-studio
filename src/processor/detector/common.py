import cv2
import numpy as np
import math
from ..zones import adjust_gamma

def order_nearest_from_largest(items: list[dict]) -> list[dict]:
    if not items:
        return []
    items.sort(key=lambda d: (d["area"], d["contrast"]), reverse=True)
    ordered = [items.pop(0)]
    while items:
        lx, ly = ordered[-1]["cx"], ordered[-1]["cy"]
        nearest = min(
            range(len(items)),
            key=lambda i: math.hypot(items[i]["cx"] - lx, items[i]["cy"] - ly) / (1.0 + math.log1p(items[i]["area"]))
        )
        ordered.append(items.pop(nearest))
    return ordered

def is_enclosed_blob(local_L: np.ndarray, core_mask: np.ndarray, ring_mask: np.ndarray) -> bool:
    ys, xs = np.where(core_mask > 0)
    if len(xs) == 0:
        return False
    cy, cx = float(np.mean(ys)), float(np.mean(xs))
    obj_mean = float(np.mean(local_L[core_mask > 0]))

    ry, rx = np.where(ring_mask > 0)
    if len(rx) < 12:
        return False
    r_vals = local_L[ry, rx]

    sectors = [
        r_vals[ry < cy - 1],
        r_vals[ry > cy + 1],
        r_vals[rx < cx - 1],
        r_vals[rx > cx + 1],
    ]
    valid_sectors = [float(np.median(s)) for s in sectors if len(s) >= 2]
    if len(valid_sectors) < 3:
        return False

    diffs = [s_val - obj_mean for s_val in valid_sectors]
    same_sign_count = max(sum(1 for d in diffs if d > 0.55), sum(1 for d in diffs if d < -0.55))
    return same_sign_count >= 3

def get_adaptive_L(img: np.ndarray, device_mask: np.ndarray, gamma: float) -> np.ndarray:
    raw_L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    bg_brightness = float(np.median(raw_L[device_mask == 0])) if np.any(device_mask == 0) else 128.0
    detect_gamma = 2.2 if bg_brightness > 180.0 else gamma
    gamma_img = adjust_gamma(img, detect_gamma)
    return cv2.cvtColor(gamma_img, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
