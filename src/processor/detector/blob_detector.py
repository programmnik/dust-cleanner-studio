import cv2
import numpy as np

def detect_broad_stains(
    L_c: np.ndarray, A_c: np.ndarray, B_c: np.ndarray,
    device_mask: np.ndarray, dist_map: np.ndarray,
    shadow_width: int, dust_sens: int, color_sens: int, scale_k: int = 121
) -> np.ndarray:
    h, w = device_mask.shape
    sh, sw = max(64, h // 4), max(64, w // 4)

    bg_small = cv2.resize((device_mask == 0).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    dist_small = cv2.resize(dist_map, (sw, sh), interpolation=cv2.INTER_AREA)
    valid_s = (bg_small > 0.5).astype(np.float32)

    k_bg = max(31, (int(scale_k) // 2) * 2 + 1)
    v11 = cv2.GaussianBlur(valid_s, (11, 11), 0) + 1e-5
    v_bg = cv2.GaussianBlur(valid_s, (k_bg, k_bg), 0) + 1e-5

    def _diff_ch(ch: np.ndarray) -> np.ndarray:
        ch_s = cv2.resize(ch, (sw, sh), interpolation=cv2.INTER_AREA) * valid_s
        return np.abs((cv2.GaussianBlur(ch_s, (11, 11), 0) / v11) - (cv2.GaussianBlur(ch_s, (k_bg, k_bg), 0) / v_bg))

    dL, dA, dB = _diff_ch(L_c), _diff_ch(A_c), _diff_ch(B_c)
    dC = np.hypot(dA, dB)

    far_s = dist_small > max(40.0, float(shadow_width) * 0.75)
    if not np.any(far_s):
        return np.zeros_like(device_mask)

    l_noise = max(0.35, float(np.median(dL[far_s]) * 1.4826))
    c_noise = max(0.30, float(np.median(dC[far_s]) * 1.4826))
    l_scale = max(0.65, 2.85 - (dust_sens / 100.0) * 1.95)
    c_scale = max(0.60, 2.75 - (color_sens / 100.0) * 1.95)

    mask_s = np.where((far_s & (dL > max(1.1, l_noise * l_scale))) | (far_s & (dC > max(0.9, c_noise * c_scale))), 255, 0).astype(np.uint8)
    mask_s = cv2.morphologyEx(mask_s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask_s = cv2.morphologyEx(mask_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    full = cv2.resize(mask_s, (w, h), interpolation=cv2.INTER_NEAREST)
    full[device_mask > 0] = 0
    return full
