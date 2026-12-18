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
    """
    Никаких глобальных искажений гаммы или растяжения гистограммы:
    чистый локальный перепад пикселей относительно ближайших соседей (15x15) в LAB.
    Одинаково точно ловит соринки и на белом фоне, и внутри глубокой тени у мыши.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB)
    L_u8, A_u8, B_u8 = cv2.split(lab)
    L_f, A_f, B_f = L_u8.astype(np.float32), A_u8.astype(np.float32), B_u8.astype(np.float32)

    not_dev = np.where(device_mask == 0, 255, 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(not_dev, cv2.DIST_L2, 5)

    # Локальный перепад относительно медианного фона (15x15) + морфология точечных выбросов
    k_m = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    l_diff = np.maximum(
        np.abs(L_f - cv2.medianBlur(L_u8, 15).astype(np.float32)),
        cv2.add(cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_m), cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_m)).astype(np.float32)
    )
    a_diff = np.abs(A_f - cv2.medianBlur(A_u8, 15).astype(np.float32)) * 1.8
    b_diff = np.abs(B_f - cv2.medianBlur(B_u8, 15).astype(np.float32)) * 1.8
    fine_map = np.maximum(l_diff, np.maximum(a_diff, b_diff))

    return L_f, A_f, B_f, L_f, A_f * 1.6, B_f * 1.6, fine_map, None, None, dist_map
