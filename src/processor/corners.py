import cv2
import numpy as np
import math
from .zones import adjust_gamma

def _detect_corner_triangle(L: np.ndarray, corner_idx: int, bg_med: float, bg_std: float) -> tuple[bool, int]:
    """
    Проверяет один из 4 углов (0: TL, 1: TR, 2: BL, 3: BR) на наличие
    треугольного перепада яркости. Возвращает (найден_ли, размер_катета_в_пикселях).
    """
    h, w = L.shape
    max_leg = min(520, int(min(h, w) * 0.42))
    min_leg = 140

    # Ориентируем патч так, чтобы проверяемый угол всегда был в (0, 0)
    if corner_idx == 0:
        patch = L[:max_leg, :max_leg]
    elif corner_idx == 1:
        patch = L[:max_leg, w - max_leg:][:, ::-1]
    elif corner_idx == 2:
        patch = L[h - max_leg:, :max_leg][::-1, :]
    else:
        patch = L[h - max_leg:, w - max_leg:][::-1, ::-1]

    yy, xx = np.mgrid[0:max_leg, 0:max_leg]
    dist_diag = xx + yy  # Манхэттенское расстояние от угла формирует гипотенузу треугольника

    # Ищем максимальный размер треугольника, где среднее отклонение от фона превышает 2.6 * bg_std
    best_leg = 0
    for leg in range(min_leg, max_leg, 30):
        tri_mask = dist_diag <= leg
        ring_mask = (dist_diag > leg) & (dist_diag <= leg + 60)
        if not np.any(ring_mask):
            continue
        tri_val = float(np.median(patch[tri_mask]))
        ring_val = float(np.median(patch[ring_mask]))
        if abs(tri_val - ring_val) > max(2.2, bg_std * 2.5):
            best_leg = leg

    return (best_leg >= min_leg), best_leg

def smudge_corner_triangles(
    working_img: np.ndarray,
    device_mask: np.ndarray,
    gamma_val: float,
    write_frame_cb=None
) -> int:
    """
    Находит треугольные фоновые перепады по углам и убирает их широким мягким
    размазыванием (340-500 px, 50% непрозрачность, до 10 проходов к углу) с проверкой.
    """
    h, w = working_img.shape[:2]
    corners_fixed = 0

    corner_coords = [
        (0, 0, 1, 1),          # Top-Left
        (w - 1, 0, -1, 1),     # Top-Right
        (0, h - 1, 1, -1),     # Bottom-Left
        (w - 1, h - 1, -1, -1) # Bottom-Right
    ]

    for c_idx, (cx, cy, dx, dy) in enumerate(corner_coords):
        L_cur = cv2.cvtColor(adjust_gamma(working_img, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        bg_vals = L_cur[device_mask == 0]
        bg_med = float(np.median(bg_vals)) if len(bg_vals) > 0 else 128.0
        bg_std = max(0.8, float(np.median(np.abs(bg_vals - bg_med)) * 1.4826))

        found, leg_size = _detect_corner_triangle(L_cur, c_idx, bg_med, bg_std)
        if not found:
            continue

        corners_fixed += 1
        # Размер кисти размазывания 340..500 px в зависимости от размера треугольника
        brush_r = max(170, min(250, int(leg_size * 0.65)))  # диаметр 340..500 px
        label = f"Smudge corner {c_idx + 1} (brush {brush_r * 2}px)"

        # Делаем до 10 протяжек с отступлением от уголка к самому углу, проверяя результат
        for stroke in range(10):
            L_check = cv2.cvtColor(adjust_gamma(working_img, gamma_val), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
            still_dirty, _ = _detect_corner_triangle(L_check, c_idx, bg_med, bg_std)
            if not still_dirty and stroke >= 3:
                break

            # Точка старта: с отступлением внутрь кадра; точка финиша: ближе к углу
            start_dist = leg_size * (1.15 - 0.04 * stroke)
            end_dist = leg_size * 0.25
            sx = int(np.clip(cx + dx * start_dist * 0.7, 0, w - 1))
            sy = int(np.clip(cy + dy * start_dist * 0.7, 0, h - 1))
            ex = int(np.clip(cx + dx * end_dist * 0.7, 0, w - 1))
            ey = int(np.clip(cy + dy * end_dist * 0.7, 0, h - 1))

            # Вырезаем область угла для быстрого мягкого размазывания
            roi_sz = min(min(h, w), int(leg_size * 1.6))
            rx1 = 0 if dx > 0 else w - roi_sz
            ry1 = 0 if dy > 0 else h - roi_sz
            rx2, ry2 = rx1 + roi_sz, ry1 + roi_sz

            roi_img = working_img[ry1:ry2, rx1:rx2].copy()
            roi_dev = device_mask[ry1:ry2, rx1:rx2]

            # Формируем треугольную маску смешивания с широким мягким пером
            yy, xx = np.mgrid[0:roi_sz, 0:roi_sz]
            ux = xx if dx > 0 else (roi_sz - 1 - xx)
            uy = yy if dy > 0 else (roi_sz - 1 - yy)
            tri_area = np.where((ux + uy) <= leg_size * 1.15, 1.0, 0.0).astype(np.float32)
            tri_area[roi_dev > 0] = 0.0

            k_blur = (brush_r // 2) * 2 + 1
            soft_mask = cv2.GaussianBlur(tri_area, (k_blur, k_blur), 0)[:, :, None]

            # Протягиваем (сдвигаем) чистую текстуру фона в сторону угла с прозрачностью 50%
            shift_x = int(dx * 18)
            shift_y = int(dy * 18)
            M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            smudged_layer = cv2.warpAffine(roi_img, M, (roi_sz, roi_sz), borderMode=cv2.BORDER_REFLECT_101)
            smudged_layer = cv2.GaussianBlur(smudged_layer, (31, 31), 0)

            # Прозрачность 50% (0.50) на каждый мазок
            alpha = soft_mask * 0.50
            blended = (smudged_layer.astype(np.float32) * alpha + roi_img.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
            working_img[ry1:ry2, rx1:rx2] = blended

            if write_frame_cb is not None:
                mid_x = (sx + ex) // 2
                mid_y = (sy + ey) // 2
                write_frame_cb(adjust_gamma(working_img, gamma_val), label, (mid_x, mid_y, brush_r, True))

    return corners_fixed
