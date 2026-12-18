import numpy as np

def score_candidate_against_shadow_plane(
    local_L: np.ndarray,
    local_A: np.ndarray,
    local_B: np.ndarray,
    core_mask: np.ndarray,
    ring_mask: np.ndarray,
    min_z_thresh: float = 1.45
) -> tuple[bool, float]:
    ry, rx = np.where(ring_mask > 0)
    cy, cx = np.where(core_mask > 0)
    if len(rx) < 8 or len(cx) == 0:
        return False, 0.0

    A_fit = np.column_stack([rx.astype(np.float32), ry.astype(np.float32), np.ones(len(rx), dtype=np.float32)])
    A_core = np.column_stack([cx.astype(np.float32), cy.astype(np.float32), np.ones(len(cx), dtype=np.float32)])

    max_z = 0.0
    for ch_arr, min_noise in ((local_L, 0.90), (local_A, 1.0), (local_B, 1.0)):
        r_vals = ch_arr[ry, rx]
        c_vals = ch_arr[cy, cx]

        coeffs, _, _, _ = np.linalg.lstsq(A_fit, r_vals, rcond=None)
        ring_res = r_vals - (A_fit @ coeffs)
        noise = max(min_noise, float(np.median(np.abs(ring_res)) * 1.4826))

        core_res = np.abs(c_vals - (A_core @ coeffs))
        peak_dev = float(np.percentile(core_res, 85))
        z_score = peak_dev / noise
        if z_score > max_z:
            max_z = z_score

    return (max_z >= min_z_thresh), max_z
