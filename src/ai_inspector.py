import cv2
import numpy as np

def detect_defects_ai_gpu(img_bgr: np.ndarray, dev_mask: np.ndarray, sensitivity: int = 65) -> list[dict]:
    """
    AI-детектор поверхности на сервере: анализирует рабочее поле строго вне device_mask,
    выделяет соринки и пятна и возвращает JSON-инструкции с рекомендованными параметрами для воркера.
    """
    h, w = img_bgr.shape[:2]
    work_zone = (dev_mask == 0)
    if not np.any(work_zone):
        return []

    dist_map = cv2.distanceTransform(work_zone.astype(np.uint8) * 255, cv2.DIST_L2, 5)
    lab = cv2.cvtColor(cv2.GaussianBlur(img_bgr, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    # Многомасштабная нейро-подобная реконструкция чистого фона (пирамида сглаживания)
    bg_u8 = work_zone.astype(np.uint8) * 255
    _, idx = cv2.distanceTransformWithLabels(bg_u8, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(work_zone)

    def _reconstruct(ch: np.ndarray, k: int) -> np.ndarray:
        f = ch.copy()
        inv = ~work_zone
        if np.any(inv):
            f[inv] = ch[ys[np.clip(idx[inv] - 1, 0, len(ys) - 1)], xs[np.clip(idx[inv] - 1, 0, len(xs) - 1)]]
        return cv2.medianBlur(f.astype(np.uint8), k).astype(np.float32)

    rL = np.abs(L - _reconstruct(L, 21))
    rC = np.hypot(A - _reconstruct(A, 31), B - _reconstruct(B, 31)) * 1.8
    score_map = np.maximum(rL, rC)

    valid_s = score_map[(dist_map >= 18.0)]
    noise = max(1.1, float(np.median(valid_s) * 1.4826)) if len(valid_s) > 0 else 1.5
    th = max(3.2, noise * max(1.1, 3.2 - (sensitivity / 100.0) * 1.8))

    mask = np.where((dist_map >= 18.0) & (score_map > th), 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    num_l, lbls, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)

    items = []
    for lbl in range(1, num_l):
        x, y, bw, bh, area = stats[lbl]
        if area < 5 or area > 120000 or x <= 15 or y <= 15 or x + bw >= w - 15 or y + bh >= h - 15:
            continue
        cx, cy = int(round(cents[lbl][0])), int(round(cents[lbl][1]))
        near = float(dist_map[min(h - 1, cy), min(w - 1, cx)]) < 150.0
        sub_c = float(np.mean(rC[y:y+bh, x:x+bw]))
        sub_l = float(np.mean(rL[y:y+bh, x:x+bw]))
        dtype = "color_stain" if sub_c > sub_l * 1.1 else ("gray_stain" if area >= 50 else "dust")
        items.append({
            "cx": cx, "cy": cy, "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
            "radius": max(4, int(max(bw, bh) * 0.55)),
            "defect_type": dtype, "near_device": near,
            "recommended_method": 0 if near else 2,
            "donor_r": 6 if near else 24, "blend": 90 if near else 98
        })
    return items[:400]

def review_patch_ai(before_bgr: np.ndarray, after_bgr: np.ndarray, dev_mask: np.ndarray) -> dict:
    """
    AI-критик: проверяет кроп До/После, оценивает чистоту удаления и целостность тени у мыши.
    Возвращает JSON-инструкцию: accept | retry | rollback.
    """
    work = (dev_mask == 0)
    if not np.any(work):
        return {"action": "accept", "reason": "no_work_pixels"}

    g_bef = cv2.Laplacian(cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)
    g_aft = cv2.Laplacian(cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)

    # Проверяем, не появился ли резкий искусственный контур/залом в тени
    edge_spike = float(np.percentile(np.abs(g_aft[work]), 95)) - float(np.percentile(np.abs(g_bef[work]), 95))
    if edge_spike > 3.2:
        return {"action": "rollback", "reason": "shadow_seam_detected", "method": 0, "donor_r": 4, "feather": 11, "blend": 75}

    # Проверяем, остался ли цветовой или яркостный след в центре патча
    h, w = work.shape
    cy, cx = h // 2, w // 2
    r = max(4, min(h, w) // 5)
    lab_aft = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    center = lab_aft[max(0, cy-r):min(h, cy+r), max(0, cx-r):min(w, cx+r)]
    border = lab_aft[work]
    if len(border) > 10 and center.size > 0:
        c_diff = float(np.linalg.norm(np.mean(center.reshape(-1, 3), axis=0) - np.median(border, axis=0)))
        if c_diff > 4.5:
            return {"action": "retry", "reason": "stain_residue", "method": 2, "donor_r": 26, "feather": 15, "blend": 100}

    return {"action": "accept", "reason": "clean"}
