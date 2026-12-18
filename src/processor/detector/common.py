import cv2
import numpy as np
import math
from .shadow_model import subtract_radial_shadow_model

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
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L_raw, A_raw, B_raw = cv2.split(lab)

    not_dev = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_dev, cv2.DIST_L2, 5)
    L_c, A_c, B_c = subtract_radial_shadow_model(L_raw, A_raw, B_raw, dist_map, shadow_width)

    bg = (device_mask == 0)
    p2, p98 = (float(np.percentile(L_c[bg], 2)), float(np.percentile(L_c[bg], 98))) if np.any(bg) else (0.0, 255.0)
    L = np.clip((L_c - p2) * (255.0 / max(22.0, p98 - p2)), 0, 255)
    A, B = A_c * 1.8, B_c * 1.8

    L_u8 = L.astype(np.uint8)
    k_m = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    l_fine = np.maximum(
        np.abs(L - cv2.medianBlur(L_u8, 17).astype(np.float32)),
        cv2.add(cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_m), cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_m)).astype(np.float32)
    )
    c_fine = np.maximum(np.abs(A - cv2.GaussianBlur(A, (21, 21), 0)), np.abs(B - cv2.GaussianBlur(B, (21, 21), 0)))
    fine_map = np.maximum(l_fine, c_fine)

    v = bg.astype(np.float32)
    v19, v71, v141 = cv2.GaussianBlur(v, (19, 19), 0) + 1e-5, cv2.GaussianBlur(v, (71, 71), 0) + 1e-5, cv2.GaussianBlur(v, (141, 141), 0) + 1e-5
    luma_stain = np.abs((cv2.GaussianBlur(L * v, (19, 19), 0) / v19) - (cv2.GaussianBlur(L * v, (71, 71), 0) / v71))

    a19, a71, a141 = cv2.GaussianBlur(A * v, (19, 19), 0) / v19, cv2.GaussianBlur(A * v, (71, 71), 0) / v71, cv2.GaussianBlur(A * v, (141, 141), 0) / v141
    b19, b71, b141 = cv2.GaussianBlur(B * v, (19, 19), 0) / v19, cv2.GaussianBlur(B * v, (71, 71), 0) / v71, cv2.GaussianBlur(B * v, (141, 141), 0) / v141
    color_stain = np.maximum(np.hypot(a19 - a71, b19 - b71), np.hypot(a19 - a141, b19 - b141))

    return L, A, B, fine_map, color_stain, luma_stain
