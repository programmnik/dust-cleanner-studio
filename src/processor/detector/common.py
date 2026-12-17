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
    Вытягивает скрытый контраст фона через CLAHE + растяжение яркости в зоне вне мыши,
    чтобы даже бледные 1-2px точки на светлом или тёмном фоне давали мощный перепад.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg_pixels = gray[device_mask == 0]
    if len(bg_pixels) > 0:
        p5 = float(np.percentile(bg_pixels, 2))
        p95 = float(np.percentile(bg_pixels, 98))
        span = max(15.0, p95 - p5)
        # Растягиваем реальный диапазон фона на всю шкалу 0..255
        stretched = np.clip((gray.astype(np.float32) - p5) * (255.0 / span), 0, 255).astype(np.uint8)
    else:
        stretched = gray

    # Локальное усиление контраста (CLAHE) проявляет мельчайшие соринки в тени и на свету
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(16, 16))
    enhanced = clahe.apply(stretched)
    return enhanced.astype(np.float32)
