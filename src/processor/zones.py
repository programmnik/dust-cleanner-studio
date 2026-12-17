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

def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def segment_three_zones(img: np.ndarray, device_padding: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from rembg import remove

    h, w = img.shape[:2]
    scale = min(1.0, 1024.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    small_bgr = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)

    # Вытягиваем света перед подачей в нейросеть, чтобы затенённые просветы внутри кабеля стали яркими
    lab_s = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    bg_l_est = float(np.median(lab_s[:, :, 0]))
    nn_input_bgr = adjust_gamma(small_bgr, 1.65) if bg_l_est > 160.0 else small_bgr
    small_rgb = cv2.cvtColor(nn_input_bgr, cv2.COLOR_BGR2RGB)

    alpha_small = remove(small_rgb, session=get_rembg_session(), only_mask=True)
    if alpha_small.ndim == 3:
        alpha_small = alpha_small[:, :, 0]

    alpha_full = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Эталон фона по периметру полного кадра
    lab_full = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab_full)

    b_sz = 12
    border = np.zeros((h, w), dtype=bool)
    border[:b_sz, :] = True
    border[-b_sz:, :] = True
    border[:, :b_sz] = True
    border[:, -b_sz:] = True

    bg_L = float(np.median(L[border]))
    bg_A = float(np.median(A[border]))
    bg_B = float(np.median(B[border]))
    std_L = max(1.2, float(np.median(np.abs(L[border] - bg_L)) * 1.4826))
    std_AB = max(0.9, float(np.median(np.hypot(A[border] - bg_A, B[border] - bg_B)) * 1.4826))

    color_z = np.hypot(A - bg_A, B - bg_B) / std_AB
    luma_z = np.abs(L - bg_L) / std_L
    visual_contrast = np.maximum(color_z, luma_z)

    # Высокий порог уверенности нейросети (235) заставляет её саму вырезать просветы между проводами
    core_obj = alpha_full >= 235
    edge_band = (alpha_full > 45) & (alpha_full < 235)
    raw_dev = np.where(core_obj | (edge_band & (visual_contrast > 3.8)), 255, 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > 1200, 255, 0)
    clean_dev = valid_labels[labels]

    # Массивный корпус заливаем целиком (чтобы не трогать детали на плате), а петли кабеля оставляем с просветами
    body_core = cv2.morphologyEx(clean_dev, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39)))
    body_cnts, _ = cv2.findContours(body_core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_body = np.zeros_like(clean_dev)
    cv2.drawContours(filled_body, body_cnts, -1, 255, thickness=cv2.FILLED)

    cables_only = cv2.bitwise_and(clean_dev, cv2.bitwise_not(filled_body))
    # Дополнительно открываем затенённые просветы внутри петель кабеля (нейтральный цвет + ярче тёмного кабеля)
    cable_pockets = (cables_only > 0) & (color_z < 3.2) & (L > bg_L * 0.58)
    cables_only[cable_pockets] = 0

    final_dev = cv2.bitwise_or(filled_body, cables_only)
    final_dev = cv2.medianBlur(final_dev, 5)

    pad = max(1, min(int(device_padding), 4))
    device_mask = cv2.dilate(final_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    near_dev = cv2.dilate(device_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (241, 241)))
    shadow_mask = cv2.bitwise_and(near_dev, cv2.bitwise_not(device_mask))
    open_bg_mask = cv2.bitwise_and(cv2.bitwise_not(near_dev), cv2.bitwise_not(device_mask))

    return device_mask, shadow_mask, open_bg_mask

def render_mask_preview(img: np.ndarray, device_mask: np.ndarray, defects: list = None) -> np.ndarray:
    preview = img.copy()
    black_layer = np.zeros_like(preview)
    blended = cv2.addWeighted(black_layer, 0.50, preview, 0.50, 0)
    preview = np.where(device_mask[:, :, None] > 0, blended, preview)

    contours, _ = cv2.findContours(device_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, (0, 255, 0), 2, cv2.LINE_AA)

    if defects:
        for d in defects:
            cx = d.cx if hasattr(d, "cx") else d["cx"]
            cy = d.cy if hasattr(d, "cy") else d["cy"]
            r = d.radius if hasattr(d, "radius") else d["radius"]
            cv2.circle(preview, (cx, cy), max(4, r), (0, 0, 255), 2, cv2.LINE_AA)

    return preview
