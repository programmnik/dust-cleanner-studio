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

def _audit_and_heal_mask_boundary(
    img: np.ndarray,
    device_mask: np.ndarray,
    bg_L: float,
    bg_A: float,
    bg_B: float,
    std_L: float,
    std_AB: float
) -> tuple[np.ndarray, str]:
    """
    Автоматический тест границы маски: проверяет полосу 1..6 px снаружи зелёного контура.
    Если нейросеть срезала угол корпуса или светлый блик на грани, тест находит
    выступающие пиксели устройства и расширяет маску, чтобы не залезть на корпус.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    color_z = np.hypot(A - bg_A, B - bg_B) / std_AB
    luma_z = np.abs(L - bg_L) / std_L

    # Узкая контрольная лента 1..8 px сразу за пределами маски
    probe_band = (cv2.dilate(device_mask, np.ones((17, 17), np.uint8)) > 0) & (device_mask == 0)

    # Признак того, что граница залезла на корпус: в контрольной ленте есть резкий перепад края
    # или цвет/глубокая темнота самого устройства
    intrusion = probe_band & ((grad > 18.0) | (color_z > 5.0) | ((L < bg_L * 0.55) & (luma_z > 10.0)))
    intrusion_u8 = np.where(intrusion, 255, 0).astype(np.uint8)

    # Отсеиваем мелкую пыль, оставляя только связные участки края корпуса (>= 15 px)
    num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(intrusion_u8, connectivity=8)
    healed_pixels = 0
    if num_l > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid = np.zeros(num_l, dtype=np.uint8)
        valid[1:] = np.where(areas >= 15, 255, 0)
        corrupted_edge = valid[lbls]
        healed_pixels = int(np.sum(corrupted_edge > 0))
        if healed_pixels > 0:
            # Расширяем защиту вокруг выявленных срезов корпуса
            patch_expand = cv2.dilate(corrupted_edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            device_mask = cv2.bitwise_or(device_mask, patch_expand)

    status = f"PASS (0 edge leaks)" if healed_pixels == 0 else f"HEALED (+{healed_pixels} px edge intrusion fixed)"
    return device_mask, status

def segment_three_zones(img: np.ndarray, device_padding: int = 5, audit_info: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from rembg import remove

    h, w = img.shape[:2]
    scale = min(1.0, 1024.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    small_bgr = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)

    # Подаём оригинальный контрастный кадр (без пересвета, который съедал светлые грани корпуса)
    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
    alpha_small = remove(small_rgb, session=get_rembg_session(), only_mask=True)
    if alpha_small.ndim == 3:
        alpha_small = alpha_small[:, :, 0]

    alpha_full = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Используем уверенный порог нейросети (115) без вырезания светлых граней пластика
    raw_dev = np.where(alpha_full >= 115, 255, 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > 1200, 255, 0)
    clean_dev = valid_labels[labels]

    # Заливаем только внутренние замкнутые дырки (плату и детали внутри корпуса),
    # не срезая внешние углы и выступы корпуса!
    inv_dev = cv2.bitwise_not(clean_dev)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(inv_dev, ff_mask, (0, 0), 128)
    interior_holes = np.where(inv_dev == 255, 255, 0).astype(np.uint8)
    clean_dev = cv2.bitwise_or(clean_dev, interior_holes)

    # Базовый защитный буфер 5 px вокруг контура
    pad = max(4, min(int(device_padding), 8))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    # Эталон фона для автоматического теста границы
    lab_border = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_b, A_b, B_b = cv2.split(lab_border)
    b_sz = 12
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

    # Запускаем встроенный тест границы маски
    device_mask, audit_status = _audit_and_heal_mask_boundary(img, device_mask, bg_L, bg_A, bg_B, std_L, std_AB)
    if audit_info is not None:
        audit_info["mask_boundary_test"] = audit_status

    near_dev = cv2.dilate(device_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (281, 281)))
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
