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

def compute_lab_anomaly_maps(img: np.ndarray, device_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Возвращает (L, A, B, fine_map, color_stain_map, luma_stain_map):
    разделяет цветовые пятна (жёлтые разводы) и яркостные перепады, чтобы тень не давала огромных кругов.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L_raw, A_raw, B_raw = cv2.split(lab)

    bg = (device_mask == 0)
    if np.any(bg):
        p2, p98 = float(np.percentile(L_raw[bg], 2)), float(np.percentile(L_raw[bg], 98))
        L = np.clip((L_raw - p2) * (255.0 / max(18.0, p98 - p2)), 0, 255)
    else:
        L = L_raw

    # Усиливаем цветовые каналы A и B в 4.0 раза для выделения даже бледно-жёлтых полос
    A = A_raw * 4.0
    B = B_raw * 4.0

    L_u8 = L.astype(np.uint8)
    A_u8 = np.clip(A_raw, 0, 255).astype(np.uint8)
    B_u8 = np.clip(B_raw, 0, 255).astype(np.uint8)

    k_micro = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    l_fine = np.maximum(
        np.abs(L - cv2.medianBlur(L_u8, 15).astype(np.float32)),
        cv2.add(cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_micro), cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_micro)).astype(np.float32)
    )
    c_fine = np.maximum(
        np.abs(A_raw - cv2.medianBlur(A_u8, 17).astype(np.float32)),
        np.abs(B_raw - cv2.medianBlur(B_u8, 17).astype(np.float32))
    ) * 4.0
    fine_map = np.maximum(l_fine, c_fine)

    valid = bg.astype(np.float32)
    v15 = cv2.GaussianBlur(valid, (15, 15), 0) + 1e-5
    v55 = cv2.GaussianBlur(valid, (55, 55), 0) + 1e-5
    v131 = cv2.GaussianBlur(valid, (131, 131), 0) + 1e-5

    luma_stain_map = np.abs((cv2.GaussianBlur(L * valid, (15, 15), 0) / v15) - (cv2.GaussianBlur(L * valid, (55, 55), 0) / v55))

    a_15 = cv2.GaussianBlur(A * valid, (15, 15), 0) / v15
    a_55 = cv2.GaussianBlur(A * valid, (55, 55), 0) / v55
    a_131 = cv2.GaussianBlur(A * valid, (131, 131), 0) / v131

    b_15 = cv2.GaussianBlur(B * valid, (15, 15), 0) / v15
    b_55 = cv2.GaussianBlur(B * valid, (55, 55), 0) / v55
    b_131 = cv2.GaussianBlur(B * valid, (131, 131), 0) / v131

    color_stain_map = np.maximum(
        np.hypot(a_15 - a_55, b_15 - b_55),
        np.hypot(a_15 - a_131, b_15 - b_131)
    )
    return L, A, B, fine_map, color_stain_map, luma_stain_map
