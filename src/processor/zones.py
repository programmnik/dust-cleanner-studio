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

def _snap_to_physical_bevel(
    img: np.ndarray,
    alpha_full: np.ndarray,
    base_mask: np.ndarray,
    bg_L: float,
    bg_A: float,
    bg_B: float,
    std_L: float,
    std_AB: float,
    bg_grad_std: float
) -> tuple[np.ndarray, str]:
    """
    Универсальная доводка края по физическому рельефу (без привязки к тёмному или светлому цвету).
    Работает одинаково для белой мыши на светлом фоне и чёрного контроллера:
    ищет внешнее ребро скоса в зоне неопределённости нейросети (alpha 20..210)
    по безразмерному Z-score градиента и цветового отличия от периметра кадра.
    """
    h, w = img.shape[:2]
    # Масштабно-инвариантный радиус поиска скоса (~0.7% от размера кадра)
    bevel_rad = max(12, int(round(max(w, h) * 0.007)))
    k_sz = bevel_rad * 2 + 1

    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    # Безразмерные отклонения (Z-scores) относительно эталона фона конкретного снимка:
    # положительные и отрицательные отклонения (белое на сером и чёрное на белом) равнозначны!
    grad_z = grad / max(1.5, bg_grad_std)
    color_z = np.hypot(A - bg_A, B - bg_B) / std_AB
    luma_z = np.abs(L - bg_L) / std_L

    outer_band = (cv2.dilate(base_mask, np.ones((k_sz, k_sz), np.uint8)) > 0) & (base_mask == 0)

    # Признак физического края/скоса объекта:
    # 1) В этой точке нейросеть видит полупрозрачный край (alpha > 20) И есть резкое ребро (grad_z > 3.2)
    # 2) ИЛИ есть явное отличие цвета/яркости от фона (color_z > 4.2 или luma_z > 5.5) вместе с ребром
    nn_uncertainty = alpha_full > 20
    physical_edge = outer_band & (
        (nn_uncertainty & (grad_z > 3.0)) |
        ((grad_z > 3.8) & ((color_z > 3.2) | (luma_z > 4.5))) |
        (color_z > 4.8)
    )

    edge_u8 = np.where(physical_edge, 255, 0).astype(np.uint8)
    close_sz = max(7, (bevel_rad // 2) * 2 + 1)
    edge_u8 = cv2.morphologyEx(edge_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_sz, close_sz)))

    num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(edge_u8, connectivity=8)
    healed_pixels = 0
    min_wall_area = max(40, int((max(w, h) * 0.004) ** 2))

    if num_l > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid = np.zeros(num_l, dtype=np.uint8)
        valid[1:] = np.where(areas >= min_wall_area, 255, 0)
        wall_mask = valid[lbls]
        healed_pixels = int(np.sum(wall_mask > 0))
        if healed_pixels > 0:
            merged = cv2.bitwise_or(base_mask, wall_mask)
            fill_sz = max(15, bevel_rad * 2 + 1)
            merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fill_sz, fill_sz)))
            base_mask = merged

    status = "PASS (universal NN edge)" if healed_pixels == 0 else f"HEALED (+{healed_pixels} px bevel snapped)"
    return base_mask, status

def segment_three_zones(img: np.ndarray, device_padding: int = 5, audit_info: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from rembg import remove

    h, w = img.shape[:2]
    scale = min(1.0, 1024.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    small_bgr = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)

    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
    alpha_small = remove(small_rgb, session=get_rembg_session(), only_mask=True)
    if alpha_small.ndim == 3:
        alpha_small = alpha_small[:, :, 0]

    alpha_full = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Уверенное ядро нейросети (alpha >= 115) — работает для мыши любого цвета
    raw_dev = np.where(alpha_full >= 115, 255, 0).astype(np.uint8)

    min_obj_area = max(500, int(w * h * 0.0001))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > min_obj_area, 255, 0)
    clean_dev = valid_labels[labels]

    # Заливаем только замкнутые внутренние полости внутри корпуса
    inv_dev = cv2.bitwise_not(clean_dev)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(inv_dev, ff_mask, (0, 0), 128)
    interior_holes = np.where(inv_dev == 255, 255, 0).astype(np.uint8)
    clean_dev = cv2.bitwise_or(clean_dev, interior_holes)

    # Калибровка фона строго по рамке текущего изображения (работает на тёмном, сером и белом столе)
    lab_border = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L_b, A_b, B_b = cv2.split(lab_border)
    gx_b = cv2.Sobel(L_b, cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(L_b, cv2.CV_32F, 0, 1, ksize=3)
    grad_b = np.hypot(gx_b, gy_b)

    b_sz = max(10, int(min(w, h) * 0.005))
    border = np.zeros((h, w), dtype=bool)
    border[:b_sz, :] = True
    border[-b_sz:, :] = True
    border[:, :b_sz] = True
    border[:, -b_sz:] = True

    bg_L = float(np.median(L_b[border]))
    bg_A = float(np.median(A_b[border]))
    bg_B = float(np.median(B_b[border]))
    std_L = max(1.2, float(np.median(np.abs(L_b[border] - bg_L)) * 1.4826))
    std_AB = max(0.9, float(np.median(np.hypot(A_b[border] - bg_A, B_b[border] - bg_B)) * 1.4826))
    bg_grad_std = max(1.5, float(np.percentile(grad_b[border], 90)))

    # Универсальная доводка скосов по физическому рельефу
    clean_dev, audit_status = _snap_to_physical_bevel(
        img, alpha_full, clean_dev, bg_L, bg_A, bg_B, std_L, std_AB, bg_grad_std
    )
    if audit_info is not None:
        audit_info["mask_boundary_test"] = audit_status

    pad = max(4, min(int(device_padding), 8))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    shadow_span = max(120, int(max(w, h) * 0.055))
    sh_k = (shadow_span // 2) * 2 + 1
    near_dev = cv2.dilate(device_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sh_k, sh_k)))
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
