import os
import cv2
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def segment_three_zones(img: np.ndarray, device_padding: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    sw, sh = w // 2, h // 2
    small_img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small_img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    b_sz = 8
    border_mask = np.zeros((sh, sw), dtype=bool)
    border_mask[:b_sz, :] = True
    border_mask[-b_sz:, :] = True
    border_mask[:, :b_sz] = True
    border_mask[:, -b_sz:] = True

    bg_L = float(np.median(L[border_mask]))
    bg_A = float(np.median(A[border_mask]))
    bg_B = float(np.median(B[border_mask]))

    std_L = max(1.5, float(np.median(np.abs(L[border_mask] - bg_L)) * 1.4826))
    std_AB = max(1.0, float(np.median(np.hypot(A[border_mask] - bg_A, B[border_mask] - bg_B)) * 1.4826))

    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    bg_grad = max(2.0, float(np.percentile(grad_mag[border_mask], 95)))

    color_dist = np.hypot(A - bg_A, B - bg_B) / std_AB
    luma_dist = np.abs(L - bg_L) / std_L

    is_sharp_edge = grad_mag > (bg_grad * 2.3)
    is_colored_body = color_dist > 4.5
    is_opaque_dark = (L < bg_L * 0.45) & (luma_dist > 12.0)

    barrier = np.where(is_sharp_edge | is_colored_body | is_opaque_dark, 255, 0).astype(np.uint8)
    # Минимальное закрытие (3x3), чтобы не схлопывать узкие просветы между витками кабеля
    barrier = cv2.morphologyEx(barrier, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    ff_img = barrier.copy()
    ff_mask = np.zeros((sh + 2, sw + 2), dtype=np.uint8)
    seeds = [(2, 2), (sw - 3, 2), (2, sh - 3), (sw - 3, sh - 3), (sw // 2, 2), (sw // 2, sh - 3)]
    for sx, sy in seeds:
        if ff_img[sy, sx] == 0:
            cv2.floodFill(ff_img, ff_mask, (sx, sy), 128)

    # Также запускаем floodFill из всех светлых внутренних карманов между проводами,
    # где цвет совпадает с фоном (color_dist < 2.5 и L близко к bg_L)
    pocket_seeds_y, pocket_seeds_x = np.where((ff_img == 0) & (color_dist < 2.5) & (L > bg_L * 0.72))
    for idx in range(0, len(pocket_seeds_x), 15):
        px, py = int(pocket_seeds_x[idx]), int(pocket_seeds_y[idx])
        if ff_img[py, px] == 0:
            cv2.floodFill(ff_img, ff_mask, (px, py), 128)

    raw_dev = np.where(ff_img != 128, 255, 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > 250, 255, 0)
    clean_dev_small = valid_labels[labels]

    clean_dev = cv2.resize(clean_dev_small, (w, h), interpolation=cv2.INTER_NEAREST)

    # Ювелирный буфер 3 px — не задевает кабель, но открывает карманы между проводами
    pad = max(3, min(int(device_padding), 5))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    near_dev = cv2.dilate(device_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (261, 261)))
    shadow_mask = cv2.bitwise_and(near_dev, cv2.bitwise_not(device_mask))
    open_bg_mask = cv2.bitwise_and(cv2.bitwise_not(near_dev), cv2.bitwise_not(device_mask))

    return device_mask, shadow_mask, open_bg_mask

def render_mask_preview(img: np.ndarray, device_mask: np.ndarray, defects: list = None) -> np.ndarray:
    """
    Закрашивает запретную зону мыши чёрным с 50% прозрачностью,
    рисует зелёный контур границы и подсвечивает красным найденные детектором пятна.
    """
    preview = img.copy()
    black_layer = np.zeros_like(preview)
    
    # 50% прозрачности чёрного на области, которую программа считает мышкой
    blended = cv2.addWeighted(black_layer, 0.50, preview, 0.50, 0)
    preview = np.where(device_mask[:, :, None] > 0, blended, preview)

    # Тонкий зелёный контур точной границы маски мыши
    contours, _ = cv2.findContours(device_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, (0, 255, 0), 2, cv2.LINE_AA)

    # Красные кружочки на всех дефектах, которые увидел детектор
    if defects:
        for d in defects:
            cx = d.cx if hasattr(d, "cx") else d["cx"]
            cy = d.cy if hasattr(d, "cy") else d["cy"]
            r = d.radius if hasattr(d, "radius") else d["radius"]
            cv2.circle(preview, (cx, cy), max(4, r), (0, 0, 255), 2, cv2.LINE_AA)

    return preview
