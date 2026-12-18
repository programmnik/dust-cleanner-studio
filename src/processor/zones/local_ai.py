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
        _REMBG_SESSION = new_session("isnet-general-use", sess_options=opts)
    return _REMBG_SESSION

def _apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def _enhance_for_local_nn(small_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    L, _, _ = cv2.split(lab)
    bg_est = float(np.median(L))

    nn_gamma = 0.58 if bg_est > 155.0 else 1.45
    gamma_bgr = _apply_gamma(small_bgr, nn_gamma)

    lab_g = cv2.cvtColor(gamma_bgr, cv2.COLOR_BGR2LAB)
    Lg, Ag, Bg = cv2.split(lab_g)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(12, 12))
    Lg_eq = clahe.apply(Lg)

    enhanced_bgr = cv2.cvtColor(cv2.merge([Lg_eq, Ag, Bg]), cv2.COLOR_LAB2BGR)
    return enhanced_bgr, nn_gamma

def run_local_isnet(img_bgr: np.ndarray, use_pre_enhance: bool = True) -> tuple[np.ndarray, str]:
    from rembg import remove

    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1024.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    small_bgr = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    if use_pre_enhance:
        proc_bgr, used_g = _enhance_for_local_nn(small_bgr)
        tag = f"Local isnet (gamma={used_g:.2f}+CLAHE)"
    else:
        proc_bgr = small_bgr
        tag = "Local isnet (raw)"

    small_rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
    alpha_small = remove(
        small_rgb,
        session=get_rembg_session(),
        only_mask=True,
        post_process_mask=False
    )
    if alpha_small.ndim == 3:
        alpha_small = alpha_small[:, :, 0]
    return cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR), tag
