import cv2
import numpy as np

def fill_donut_holes(core_mask: np.ndarray) -> np.ndarray:
    h, w = core_mask.shape
    padded = cv2.copyMakeBorder(core_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inv = cv2.bitwise_not(padded)
    cv2.floodFill(inv, np.zeros((h + 4, w + 4), dtype=np.uint8), (0, 0), 128)
    holes = np.where(inv[1:-1, 1:-1] == 255, 255, 0).astype(np.uint8)
    return cv2.bitwise_or(core_mask, holes)

def check_topological_enclosure_and_contrast(
    local_L: np.ndarray, local_A: np.ndarray, local_B: np.ndarray,
    core_mask: np.ndarray, local_dev: np.ndarray, ring_sz: int, min_z_thresh: float = 1.45
) -> tuple[bool, float, np.ndarray]:
    solid_core = fill_donut_holes(core_mask)
    solid_core[local_dev > 0] = 0
    if not np.any(solid_core > 0):
        return False, 0.0, solid_core

    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_sz, ring_sz))
    outer_halo = cv2.bitwise_and(cv2.dilate(solid_core, ring_k), cv2.bitwise_not(solid_core))
    ring_mask = cv2.bitwise_and(outer_halo, cv2.bitwise_not(local_dev))
    if int(np.sum(ring_mask > 0)) < 10:
        return False, 0.0, solid_core

    ry, rx = np.where(ring_mask > 0)
    cy, cx = np.where(solid_core > 0)
    A_fit = np.column_stack([rx.astype(np.float32), ry.astype(np.float32), np.ones(len(rx), dtype=np.float32)])
    A_core = np.column_stack([cx.astype(np.float32), cy.astype(np.float32), np.ones(len(cx), dtype=np.float32)])

    max_z = 0.0
    # Низкий порог шума для цветовых каналов A и B (0.45) позволяет уверенно ловить бледно-жёлтые полосы
    for ch_arr, min_noise in ((local_L, 0.80), (local_A, 0.45), (local_B, 0.45)):
        r_vals, c_vals = ch_arr[ry, rx], ch_arr[cy, cx]
        coeffs, _, _, _ = np.linalg.lstsq(A_fit, r_vals, rcond=None)
        noise = max(min_noise, float(np.median(np.abs(r_vals - (A_fit @ coeffs))) * 1.4826))
        z_score = float(np.percentile(np.abs(c_vals - (A_core @ coeffs)), 85)) / noise
        if z_score > max_z:
            max_z = z_score

    return (max_z >= min_z_thresh), max_z, solid_core
