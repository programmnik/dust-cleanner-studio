import cv2
import numpy as np

def run_local_fallback(img_bgr: np.ndarray) -> tuple[np.ndarray, str]:
    from rembg import remove, new_session
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1024.0 / max(w, h))
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    alpha = remove(rgb, session=new_session("u2netp"), only_mask=True)
    if alpha.ndim == 3:
        alpha = alpha[:, :, 0]
    return cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR), "Local fallback (u2netp)"
