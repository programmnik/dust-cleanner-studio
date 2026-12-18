import gc
import cv2
import numpy as np
from .cloud_ai import call_cloud_segmentation
from .local_ai import run_local_isnet

def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def _universal_edge_safety_expand(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Универсальная доводка края для белых и чёрных мышей:
    в узкой полосе 12 px снаружи маски ищет резкие физические ступеньки (Sobel градиент
    по яркости и цвету в LAB), чтобы накрыть бликующие скосы белых и чёрных корпусов.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    grad_L = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3))
    grad_C = np.hypot(cv2.Sobel(A, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(B, cv2.CV_32F, 0, 1, ksize=3))

    probe = (cv2.dilate(mask, np.ones((25, 25), np.uint8)) > 0) & (mask == 0)
    # Резкая грань корпуса (работает и на белом пластике, и на чёрном)
    strong_rim = probe & ((grad_L > 14.0) | (grad_C > 6.5))
    rim_u8 = np.where(strong_rim, 255, 0).astype(np.uint8)

    num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(rim_u8, connectivity=8)
    if num_l > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid = np.zeros(num_l, dtype=np.uint8)
        valid[1:] = np.where(areas >= 35, 255, 0)
        rim_clean = valid[lbls]
        if np.any(rim_clean > 0):
            merged = cv2.bitwise_or(mask, rim_clean)
            mask = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    return mask

def segment_three_zones(
    img: np.ndarray,
    device_padding: int = 6,
    audit_info: dict | None = None,
    seg_mode: int = 0,
    hf_token: str = "",
    hf_model: str = "ZhengPeng7/BiRefNet_demo",
    bg_confidence: int = 96
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    alpha_full = None
    source_label = ""

    if seg_mode in (0, 1):
        if not hf_token:
            if seg_mode == 1:
                raise RuntimeError("Не указан HF_TOKEN в настройках или в env/.env!")
            source_label = "Local fallback (нет токена HF)"
        else:
            try:
                alpha_full, source_label = call_cloud_segmentation(img, hf_token, hf_model)
            except Exception as e:
                if seg_mode == 1:
                    raise RuntimeError(f"Ошибка облачного API: {e}")
                source_label = f"Local fallback ({str(e)[:55]})"

    if alpha_full is None:
        alpha_full, local_tag = run_local_isnet(img, use_pre_enhance=False)
        source_label = local_tag if not source_label else f"{local_tag} [{source_label}]"

    # Гарантируем консервативный порог (по умолчанию 96% -> alpha >= 10)
    conf_clamped = max(50, min(99, int(bg_confidence)))
    alpha_thresh = max(3, int(round(255.0 * (1.0 - conf_clamped / 100.0))))

    raw_dev = np.where(alpha_full >= alpha_thresh, 255, 0).astype(np.uint8)
    del alpha_full

    min_obj_area = max(500, int(w * h * 0.0001))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > min_obj_area, 255, 0)
    clean_dev = valid_labels[labels]

    # Заливаем внутренние замкнутые полости корпуса
    inv_dev = cv2.bitwise_not(clean_dev)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(inv_dev, ff_mask, (0, 0), 128)
    interior_holes = np.where(inv_dev == 255, 255, 0).astype(np.uint8)
    clean_dev = cv2.bitwise_or(clean_dev, interior_holes)

    # Универсальная доводка края по градиенту LAB (защита белых и чёрных скосов)
    clean_dev = _universal_edge_safety_expand(img, clean_dev)

    pad = max(3, min(int(device_padding), 25))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    if audit_info is not None:
        audit_info["mask_boundary_test"] = f"{source_label} | conf={conf_clamped}% (alpha>={alpha_thresh}, pad={pad}px)"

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
