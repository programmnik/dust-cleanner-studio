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
        # isnet-general-use гораздо точнее держит края и тонкие провода, чем u2netp
        _REMBG_SESSION = new_session("isnet-general-use", sess_options=opts)
    return _REMBG_SESSION

def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def segment_three_zones(img: np.ndarray, device_padding: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from rembg import remove

    h, w = img.shape[:2]
    # 1024px вместо 640px сохраняет детализацию петель кабеля без перерасхода ОЗУ
    scale = min(1.0, 1024.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    small_bgr = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

    alpha_small = remove(small_rgb, session=get_rembg_session(), only_mask=True)
    if alpha_small.ndim == 3:
        alpha_small = alpha_small[:, :, 0]

    # Переносим альфу на полный размер с билинейным сглаживанием, чтобы убрать лесенку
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

    visual_contrast = np.maximum(
        np.hypot(A - bg_A, B - bg_B) / std_AB,
        np.abs(L - bg_L) / std_L
    )

    # Убираем мыльный ореол нейросети: там, где alpha < 220, требуем реальный контраст объекта (> 3.8)
    core_obj = alpha_full >= 220
    edge_band = (alpha_full > 40) & (alpha_full < 220)
    raw_dev = np.where(core_obj | (edge_band & (visual_contrast > 3.8)), 255, 0).astype(np.uint8)

    # Убираем мелкие случайные точки
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > 1200, 255, 0)
    clean_dev = valid_labels[labels]

    # Массивный корпус заливаем целиком (платы, детали), а петли кабеля открываем
    body_core = cv2.morphologyEx(clean_dev, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    body_cnts, _ = cv2.findContours(body_core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_body = np.zeros_like(clean_dev)
    cv2.drawContours(filled_body, body_cnts, -1, 255, thickness=cv2.FILLED)

    cables_only = cv2.bitwise_and(clean_dev, cv2.bitwise_not(filled_body))
    # Внутри петель кабеля открываем просветы фона (visual_contrast < 3.5)
    cables_only[(cables_only > 0) & (visual_contrast < 3.5)] = 0

    final_dev = cv2.bitwise_or(filled_body, cables_only)

    # Сглаживаем контур медианным фильтром на полном разрешении — убирает "ребристость"
    final_dev = cv2.medianBlur(final_dev, 7)

    # Минимальный защитный отступ (по умолчанию 2 px)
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
