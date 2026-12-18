import cv2
import numpy as np
import math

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

def compute_lab_anomaly_maps(img: np.ndarray, device_mask: np.ndarray, shadow_width: int = 150):
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L_raw, A_raw, B_raw = cv2.split(lab)

    not_dev = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_dev, cv2.DIST_L2, 5)

    bg = (device_mask == 0)
    p2, p98 = (float(np.percentile(L_raw[bg], 2)), float(np.percentile(L_raw[bg], 98))) if np.any(bg) else (0.0, 255.0)
    L = np.clip((L_raw - p2) * (255.0 / max(25.0, p98 - p2)), 0, 255)
    A, B = A_raw * 1.6, B_raw * 1.6

    # Локальный детектор мелкой пыли и соринок (работает одинаково и в тени, и на свету)
    L_u8 = L.astype(np.uint8)
    k_m = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    l_fine = np.maximum(
        np.abs(L - cv2.medianBlur(L_u8, 15).astype(np.float32)),
        cv2.add(cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_m), cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_m)).astype(np.float32)
    )
    c_fine = np.maximum(np.abs(A - cv2.GaussianBlur(A, (19, 19), 0)), np.abs(B - cv2.GaussianBlur(B, (19, 19), 0)))
    fine_map = np.maximum(l_fine, c_fine)

    return L_raw, A_raw, B_raw, L, A, B, fine_map, None, None, dist_map
