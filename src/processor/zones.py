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
        _REMBG_SESSION = new_session("u2netp", sess_options=opts)
    return _REMBG_SESSION

def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def segment_three_zones(img: np.ndarray, device_padding: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from rembg import remove

    h, w = img.shape[:2]
    scale = min(1.0, 640.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    small_bgr = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

    alpha_small = remove(small_rgb, session=get_rembg_session(), only_mask=True)
    if alpha_small.ndim == 3:
        alpha_small = alpha_small[:, :, 0]

    # Вычисляем эталон фона и карту резких границ на уменьшенной копии
    lab = cv2.cvtColor(cv2.GaussianBlur(small_bgr, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    b_sz = 8
    border = np.zeros((sh, sw), dtype=bool)
    border[:b_sz, :] = True
    border[-b_sz:, :] = True
    border[:, :b_sz] = True
    border[:, -b_sz:] = True

    bg_L = float(np.median(L[border]))
    bg_A = float(np.median(A[border]))
    bg_B = float(np.median(B[border]))
    std_L = max(1.2, float(np.median(np.abs(L[border] - bg_L)) * 1.4826))
    std_AB = max(0.9, float(np.median(np.hypot(A[border] - bg_A, B[border] - bg_B)) * 1.4826))

    # Реальный физический контраст относительно фона (глаз видит резкий перепад)
    color_z = np.hypot(A - bg_A, B - bg_B) / std_AB
    luma_z = np.abs(L - bg_L) / std_L
    visual_contrast = np.maximum(color_z, luma_z)

    # 1. Притягиваем границу нейросети к реальному контрасту:
    # В пограничной зоне нейросети (alpha 40..220) оставляем пиксель частью объекта ТОЛЬКО если там есть реальный контраст (> 3.2)
    core_obj = alpha_small > 210
    edge_band = (alpha_small > 35) & (alpha_small <= 210)
    snapped_edge = edge_band & (visual_contrast > 3.2)
    raw_dev = np.where(core_obj | snapped_edge, 255, 0).astype(np.uint8)

    # Убираем мелкий шум
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > 400, 255, 0)
    clean_small = valid_labels[labels]

    # 2. Разделяем массивный корпус (открытие 17x17) и тонкие петли кабеля:
    # Внутри корпуса заливаем все дырки (платы/детали), а внутри петель кабеля открываем просветы фона!
    body_core = cv2.morphologyEx(clean_small, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    body_cnts, _ = cv2.findContours(body_core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_body = np.zeros_like(clean_small)
    cv2.drawContours(filled_body, body_cnts, -1, 255, thickness=cv2.FILLED)

    # Всё, что в clean_small, но вне массивного корпуса — это провода
    cables_only = cv2.bitwise_and(clean_small, cv2.bitwise_not(filled_body))
    # Внутри петель проводов вырезаем всё, что по цвету и яркости совпадает с фоном (visual_contrast < 2.8)
    cable_holes = (cables_only > 0) & (visual_contrast < 2.8)
    cables_only[cable_holes] = 0

    final_small = cv2.bitwise_or(filled_body, cables_only)
    # Сглаживаем ступеньки границы
    final_small = cv2.morphologyEx(final_small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    clean_dev = cv2.resize(final_small, (w, h), interpolation=cv2.INTER_NEAREST)

    # 3. Делаем чёткий, контролируемый отступ (padding) строго по границе
    pad = max(2, min(int(device_padding), 6))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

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
