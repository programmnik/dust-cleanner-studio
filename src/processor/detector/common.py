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
    """
    Чистое линейное растяжение диапазона фона в канале L (без CLAHE, который
    раздувает зерно матрицы на пустом фоне при пакетной обработке).
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L_raw = lab[:, :, 0].astype(np.float32)

    bg_mask = (device_mask == 0)
    if np.any(bg_mask):
        bg_pixels = L_raw[bg_mask]
        p2 = float(np.percentile(bg_pixels, 2))
        p98 = float(np.percentile(bg_pixels, 98))
        span = max(20.0, p98 - p2)
        stretched = np.clip((L_raw - p2) * (255.0 / span), 0, 255)
    else:
        stretched = L_raw

    # Лёгкое сглаживание 3x3 убирает однопиксельное зерно матрицы, сохраняя все реальные соринки
    return cv2.GaussianBlur(stretched, (3, 3), 0)
