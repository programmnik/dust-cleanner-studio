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
        # BiRefNet-general-lite — современная высокоточная модель для предметной сегментации,
        # которая держит ровные геометрические грани, светлые скосы и тонкие провода без зазубрин
        _REMBG_SESSION = new_session("birefnet-general-lite", sess_options=opts)
    return _REMBG_SESSION

def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def segment_three_zones(img: np.ndarray, device_padding: int = 3, audit_info: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from rembg import remove

    h, w = img.shape[:2]
    # Подаём 1280px, чтобы BiRefNet сохранил ровную геометрию граней и проводов
    scale = min(1.0, 1280.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    small_bgr = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)

    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
    alpha_small = remove(small_rgb, session=get_rembg_session(), only_mask=True)
    if alpha_small.ndim == 3:
        alpha_small = alpha_small[:, :, 0]

    # Плавная интерполяция Ланцоша на полный размер исключает «лесенку» и волны на краях
    alpha_full = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LANCZOS4)

    # Порог 95 позволяет захватить даже полупрозрачные фаски и светло-серые скосы корпуса
    raw_dev = np.where(alpha_full >= 95, 255, 0).astype(np.uint8)

    min_obj_area = max(500, int(w * h * 0.0001))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > min_obj_area, 255, 0)
    clean_dev = valid_labels[labels]

    # Заливаем только замкнутые внутренние дырки внутри платы/корпуса
    inv_dev = cv2.bitwise_not(clean_dev)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(inv_dev, ff_mask, (0, 0), 128)
    interior_holes = np.where(inv_dev == 255, 255, 0).astype(np.uint8)
    clean_dev = cv2.bitwise_or(clean_dev, interior_holes)

    # Небольшое сглаживание контура без волн
    clean_dev = cv2.GaussianBlur(clean_dev, (7, 7), 0)
    clean_dev = np.where(clean_dev >= 128, 255, 0).astype(np.uint8)

    pad = max(2, min(int(device_padding), 6))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    if audit_info is not None:
        audit_info["mask_boundary_test"] = f"BiRefNet-lite 1280px (pad={pad}px)"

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
