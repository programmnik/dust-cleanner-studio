import os
import cv2
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

_REMBG_SESSION = None

def get_rembg_session():
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        import onnxruntime as ort
        from rembg import new_session

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _REMBG_SESSION = new_session("u2net", sess_options=opts)
    return _REMBG_SESSION

def run_local_isnet(img_bgr: np.ndarray, use_pre_enhance: bool = False) -> tuple[np.ndarray, str]:
    from rembg import remove

    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1280.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    small_bgr = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

    alpha_small = remove(
        small_rgb,
        session=get_rembg_session(),
        only_mask=True,
        post_process_mask=False
    )
    if alpha_small.ndim == 3:
        alpha_small = alpha_small[:, :, 0]
    return cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR), "Local u2net (1280px raw)"
