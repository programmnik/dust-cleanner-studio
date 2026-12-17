import os
import gc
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

def _snap_universal_bevel_contours(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Универсальная доводка края для мыши ЛЮБОЙ формы (прямоугольной, круглой, обтекаемой)
    и ЛЮБОГО цвета (белой, чёрной, цветной):
    ищет любые протяжённые дуги/линии сгиба в полосе 0.9% от размера кадра снаружи маски
    и плавно присоединяет их к корпусу без волн.
    """
    h, w = img.shape[:2]
    band_r = max(22, int(round(max(w, h) * 0.0085)))
    outer_band = (cv2.dilate(mask, np.ones((band_r * 2 + 1, band_r * 2 + 1), np.uint8)) > 0) & (mask == 0)

    # Используем градиент в цветовом пространстве LAB (чувствителен и к белым граням, и к цвету)
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    # Адаптивный Canny по статистике яркости и цветности текущего кадра
    med_L = max(20.0, float(np.median(L)))
    edges_L = cv2.Canny(L, int(med_L * 0.12), int(med_L * 0.28))
    edges_A = cv2.Canny(A, 8, 22)
    edges_B = cv2.Canny(B, 8, 22)

    edges = cv2.bitwise_or(edges_L, cv2.bitwise_or(edges_A, edges_B))
    edges[~outer_band] = 0

    # Склеиваем близкие звенья дуги/линии края
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # Отбираем только протяжённые физические рёбра/дуги корпуса (длина дуги >= 45 px), игнорируя мелкую пыль
    min_arc = max(45.0, max(w, h) * 0.012)
    cnts, _ = cv2.findContours(edges_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edge_canvas = np.zeros_like(mask)
    has_edges = False
    for c in cnts:
        if cv2.arcLength(c, closed=False) >= min_arc:
            cv2.drawContours(edge_canvas, [c], -1, 255, thickness=4)
            has_edges = True

    added_px = 0
    if has_edges:
        combined = cv2.bitwise_or(mask, edge_canvas)
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_r, band_r))
        healed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, close_k)
        added_px = max(0, int(np.sum(healed > 0)) - int(np.sum(mask > 0)))
        if added_px > 0:
            mask = healed

    return mask, added_px

def segment_three_zones(img: np.ndarray, device_padding: int = 4, audit_info: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from rembg import remove

    h, w = img.shape[:2]
    scale = min(1.0, 1024.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    small_bgr = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)

    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
    alpha_small = remove(
        small_rgb,
        session=get_rembg_session(),
        only_mask=True,
        post_process_mask=True
    )
    if alpha_small.ndim == 3:
        alpha_small = alpha_small[:, :, 0]

    alpha_full = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)
    del small_bgr, small_rgb, alpha_small

    raw_dev = np.where(alpha_full >= 60, 255, 0).astype(np.uint8)
    del alpha_full

    min_obj_area = max(500, int(w * h * 0.0001))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > min_obj_area, 255, 0)
    clean_dev = valid_labels[labels]

    inv_dev = cv2.bitwise_not(clean_dev)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(inv_dev, ff_mask, (0, 0), 128)
    interior_holes = np.where(inv_dev == 255, 255, 0).astype(np.uint8)
    clean_dev = cv2.bitwise_or(clean_dev, interior_holes)

    # Универсальная доводка края для мыши любой формы и цвета
    clean_dev, snapped_px = _snap_universal_bevel_contours(img, clean_dev)

    # Плавное сглаживание контура без волн (GaussianBlur + порог 128)
    smooth_dev = cv2.GaussianBlur(clean_dev, (13, 13), 0)
    smooth_dev = np.where(smooth_dev >= 128, 255, 0).astype(np.uint8)

    pad = max(3, min(int(device_padding), 6))
    device_mask = cv2.dilate(smooth_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    if audit_info is not None:
        audit_info["mask_boundary_test"] = f"Universal LAB-Canny + isnet (+{snapped_px} px, pad={pad}px)"

    shadow_span = max(120, int(max(w, h) * 0.055))
    sh_k = (shadow_span // 2) * 2 + 1
    near_dev = cv2.dilate(device_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sh_k, sh_k)))
    shadow_mask = cv2.bitwise_and(near_dev, cv2.bitwise_not(device_mask))
    open_bg_mask = cv2.bitwise_and(cv2.bitwise_not(near_dev), cv2.bitwise_not(device_mask))

    gc.collect()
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
