import cv2
import numpy as np
import math

def build_spot_geometry(
    solid_core: np.ndarray, local_dev: np.ndarray,
    ix: int, iy: int, bx1: int, by1: int, near_dev: bool
) -> tuple[np.ndarray, int, int, float, float, bool] | None:
    cnts, _ = cv2.findContours(solid_core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (rw, rh), ang = (cv2.minAreaRect(cnts[0])[1], cv2.minAreaRect(cnts[0])[2]) if cnts else ((1.0, 1.0), 0.0)
    short_s, long_s = max(1.0, min(rw, rh)), max(rw, rh)
    is_elong = (long_s / short_s) >= 2.2
    axis_ang = math.radians(ang + (90.0 if rw < rh else 0.0))

    dil_k = 3 if near_dev else 9
    l_mask = cv2.dilate(solid_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)))
    l_mask[local_dev > 0] = 0
    if not np.any(l_mask > 0):
        return None

    dys, dxs = np.where(local_dev > 0)
    if len(dxs) > 0:
        e_ang = math.atan2((iy - by1) - float(np.mean(dys)), (ix - bx1) - float(np.mean(dxs)))
    else:
        e_ang = (axis_ang + 1.57) if is_elong else 0.0

    spot_r = max(int(math.ceil(max(long_s * 0.5, 2.0))) + 2, 3)
    raw_b = int(short_s * 0.6) if is_elong else int(spot_r * 0.45)
    brush_r = max(2, min(9 if near_dev else 22, max(2, raw_b)))
    return l_mask, spot_r, brush_r, e_ang, axis_ang, is_elong
