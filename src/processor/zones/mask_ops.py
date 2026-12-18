import gc
import cv2
import numpy as np
from .cloud_ai import call_cloud_segmentation
from .local_ai import run_local_isnet

def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def _resolve_double_edge_and_glare(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int, bool]:
    """
    Анализирует 1D-профиль резкого перепада (производную по нормали, без привязки к цвету):
    1. Двигает границу СТРОГО НАРУЖУ (уменьшение площади запрещено).
    2. Если на краю есть блик (светлый пик, переходящий в тень), накрывает участок с запасом
       на тень и ставит флаг needs_human_review = True.
    """
    h, w = img.shape[:2]
    max_search_px = max(32, int(round(max(w, h) * 0.012)))

    lab = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(lab, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    # Эталон яркости чистого фона по периметру
    b_sz = 12
    border = np.zeros((h, w), dtype=bool)
    border[:b_sz, :] = True
    border[-b_sz:, :] = True
    border[:, :b_sz] = True
    border[:, -b_sz:] = True
    bg_L = float(np.median(L[border]))

    # Калибруем порог резкого скачка/спада по производной на чистом фоне
    gx_L = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy_L = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gx_A = cv2.Sobel(A, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy_A = cv2.Sobel(A, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gx_B = cv2.Sobel(B, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy_B = cv2.Sobel(B, cv2.CV_32F, 0, 1, ksize=3) / 4.0

    step_mag = np.maximum(np.hypot(gx_L, gy_L), np.hypot(gx_A, gy_A) + np.hypot(gx_B, gy_B))

    not_mask = cv2.bitwise_not(mask)
    dist_out = cv2.distanceTransform(not_mask, cv2.DIST_L2, 5)
    far_bg = dist_out > (max_search_px * 2.5)
    bg_step_noise = max(1.0, float(np.percentile(step_mag[far_bg], 92))) if np.any(far_bg) else 1.8
    sharp_drop_thresh = bg_step_noise * 2.3

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return mask, 0, False

    # Нормали строго НАРУЖУ от тела маски
    dist_in = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    nx_map = -cv2.Sobel(dist_in, cv2.CV_32F, 1, 0, ksize=5)
    ny_map = -cv2.Sobel(dist_in, cv2.CV_32F, 0, 1, ksize=5)

    shift_canvas = np.zeros_like(mask)
    shifted_points = 0
    glare_ambiguous_points = 0

    for cnt in contours:
        if len(cnt) < 40:
            continue
        pts = cnt[::4, 0, :]
        for px, py in pts:
            vx = float(nx_map[py, px])
            vy = float(ny_map[py, px])
            norm = float(np.hypot(vx, vy))
            if norm < 1e-4:
                continue
            vx /= norm
            vy /= norm

            # Собираем 1D-профиль вдоль нормали наружу (1..max_search_px)
            prof_L = []
            prof_step = []
            coords = []
            for d in range(1, max_search_px + 1):
                sx = int(round(px + vx * d))
                sy = int(round(py + vy * d))
                if sx < 2 or sy < 2 or sx >= w - 2 or sy >= h - 2 or mask[sy, sx] > 0:
                    break
                prof_L.append(float(L[sy, sx]))
                # Проекция градиента строго на направление нормали (резкий скачок или спад)
                dL_dn = abs(float(gx_L[sy, sx]) * vx + float(gy_L[sy, sx]) * vy)
                dC_dn = abs(float(gx_A[sy, sx]) * vx + float(gy_A[sy, sx]) * vy) + abs(float(gx_B[sy, sx]) * vx + float(gy_B[sy, sx]) * vy)
                prof_step.append(max(dL_dn, dC_dn))
                coords.append((sx, sy))

            if len(prof_L) < 10:
                continue

            # Ищем второй резкий переход (пик производной) после первого края (индекс >= 6)
            best_idx = -1
            best_step = 0.0
            for i in range(6, len(prof_step)):
                if prof_step[i] > sharp_drop_thresh and prof_step[i] >= best_step * 0.85:
                    best_step = max(best_step, prof_step[i])
                    best_idx = i

            # Проверяем наличие блика на краю: светлый пик (близкий к bg_L), за которым идёт спад в тень
            has_glare_shadow = False
            peak_near = max(prof_L[:min(12, len(prof_L))])
            min_after = min(prof_L[min(6, len(prof_L)-1):])
            if (peak_near > bg_L * 0.82) and ((peak_near - min_after) > 12.0):
                has_glare_shadow = True
                glare_ambiguous_points += 1
                # При блике захватываем с запасом на тень (минимум 75% глубины сканирования)
                best_idx = max(best_idx, int(len(coords) * 0.75))

            if best_idx >= 6:
                ex, ey = coords[best_idx]
                cv2.line(shift_canvas, (int(px), int(py)), (ex, ey), 255, thickness=7)
                shifted_points += 1

    needs_human_review = glare_ambiguous_points >= 12
    if shifted_points == 0:
        return mask, 0, needs_human_review

    close_sz = max(15, (max_search_px // 2) * 2 + 1)
    shift_filled = cv2.morphologyEx(shift_canvas, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_sz, close_sz)))

    # Гарантия: только расширение наружу (bitwise_or), уменьшение площади в сторону мыши исключено
    new_mask = cv2.bitwise_or(mask, shift_filled)
    added_px = max(0, int(np.sum(new_mask > 0)) - int(np.sum(mask > 0)))
    return new_mask, added_px, needs_human_review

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

    inv_dev = cv2.bitwise_not(clean_dev)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(inv_dev, ff_mask, (0, 0), 128)
    interior_holes = np.where(inv_dev == 255, 255, 0).astype(np.uint8)
    clean_dev = cv2.bitwise_or(clean_dev, interior_holes)

    # Поиск резкого перепада по нормали + безопасный захват с тенью при бликах
    clean_dev, shifted_px, needs_review = _resolve_double_edge_and_glare(img, clean_dev)

    smooth_dev = cv2.GaussianBlur(clean_dev, (9, 9), 0)
    smooth_dev = np.where(smooth_dev >= 128, 255, 0).astype(np.uint8)
    # Гарантируем, что сглаживание не уменьшило площадь маски внутрь устройства
    clean_dev = cv2.bitwise_or(clean_dev, smooth_dev)

    pad = max(3, min(int(device_padding), 25))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    if audit_info is not None:
        review_flag = " | [NEEDS_HUMAN_REVIEW: glare+shadow]" if needs_review else " | [OK]"
        audit_info["mask_boundary_test"] = (
            f"{source_label} | conf={conf_clamped}% | outward_shift=+{shifted_px}px | pad={pad}px{review_flag}"
        )
        audit_info["needs_human_review"] = needs_review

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
