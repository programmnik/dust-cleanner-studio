import cv2
import numpy as np

def fill_donut_holes(core_mask: np.ndarray) -> np.ndarray:
    """Топология бублика: заливает любые замкнутые внутренние дырки внутри пятна под одну гребёнку."""
    h, w = core_mask.shape
    padded = cv2.copyMakeBorder(core_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inv = cv2.bitwise_not(padded)
    cv2.floodFill(inv, np.zeros((h + 4, w + 4), dtype=np.uint8), (0, 0), 128)
    holes = np.where(inv[1:-1, 1:-1] == 255, 255, 0).astype(np.uint8)
    return cv2.bitwise_or(core_mask, holes)

def check_topological_enclosure_and_contrast(
    local_L: np.ndarray,
    local_A: np.ndarray,
    local_B: np.ndarray,
    core_mask: np.ndarray,
    local_dev: np.ndarray,
    ring_sz: int,
    min_z_thresh: float = 1.45
) -> tuple[bool, float, np.ndarray]:
    # 1. Заливаем центр бублика, превращая кольцо в сплошное пятно
    solid_core = fill_donut_holes(core_mask)

    # 2. Топологический критерий: пятно можно обхватить!
    # Если контур примыкает к маске мыши (касается корпуса), это тень от мыши, а не обхватываемое пятно.
    touch_dev = cv2.dilate(solid_core, np.ones((3, 3), np.uint8)) & (local_dev > 0)
    if np.any(touch_dev):
        return False, 0.0, solid_core

    # Строим замкнутое внешнее кольцо обхвата (минимум 75% кольца должно лежать на чистом фоне вне мыши)
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_sz, ring_sz))
    outer_halo = cv2.bitwise_and(cv2.dilate(solid_core, ring_k), cv2.bitwise_not(solid_core))
    total_halo_px = int(np.sum(outer_halo > 0))
    ring_mask = cv2.bitwise_and(outer_halo, cv2.bitwise_not(local_dev))
    valid_ring_px = int(np.sum(ring_mask > 0))

    if total_halo_px == 0 or (valid_ring_px / float(total_halo_px)) < 0.65 or valid_ring_px < 10:
        return False, 0.0, solid_core

    # 3. Локальная плоскость освещения по кольцу обхвата (не зависит от отказавших ламп)
    ry, rx = np.where(ring_mask > 0)
    cy, cx = np.where(solid_core > 0)
    A_fit = np.column_stack([rx.astype(np.float32), ry.astype(np.float32), np.ones(len(rx), dtype=np.float32)])
    A_core = np.column_stack([cx.astype(np.float32), cy.astype(np.float32), np.ones(len(cx), dtype=np.float32)])

    max_z = 0.0
    for ch_arr, min_noise in ((local_L, 0.90), (local_A, 1.0), (local_B, 1.0)):
        r_vals, c_vals = ch_arr[ry, rx], ch_arr[cy, cx]
        coeffs, _, _, _ = np.linalg.lstsq(A_fit, r_vals, rcond=None)
        noise = max(min_noise, float(np.median(np.abs(r_vals - (A_fit @ coeffs))) * 1.4826))
        z_score = float(np.percentile(np.abs(c_vals - (A_core @ coeffs)), 85)) / noise
        if z_score > max_z:
            max_z = z_score

    return (max_z >= min_z_thresh), max_z, solid_core
