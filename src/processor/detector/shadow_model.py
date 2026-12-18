import numpy as np

def subtract_radial_shadow_model(
    L: np.ndarray, A: np.ndarray, B: np.ndarray,
    dist_map: np.ndarray, shadow_width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    L_corr, A_corr, B_corr = L.copy(), A.copy(), B.copy()
    max_d = max(20, int(shadow_width))
    far_mask = dist_map > max_d
    if not np.any(far_mask):
        return L_corr, A_corr, B_corr

    base_L = float(np.median(L[far_mask]))
    base_A = float(np.median(A[far_mask]))
    base_B = float(np.median(B[far_mask]))

    step = 4
    prof_d, prof_dL, prof_dA, prof_dB = [], [], [], []
    for d0 in range(0, max_d, step):
        band = (dist_map > d0) & (dist_map <= d0 + step)
        if np.sum(band) >= 40:
            prof_d.append(d0 + step * 0.5)
            prof_dL.append(float(np.median(L[band])) - base_L)
            prof_dA.append(float(np.median(A[band])) - base_A)
            prof_dB.append(float(np.median(B[band])) - base_B)

    if len(prof_d) >= 3:
        prof_d.append(float(max_d + step))
        prof_dL.append(0.0)
        prof_dA.append(0.0)
        prof_dB.append(0.0)
        in_sh = (dist_map > 0) & (dist_map <= max_d)
        dv = dist_map[in_sh]
        L_corr[in_sh] -= np.interp(dv, prof_d, prof_dL).astype(np.float32)
        A_corr[in_sh] -= np.interp(dv, prof_d, prof_dA).astype(np.float32)
        B_corr[in_sh] -= np.interp(dv, prof_d, prof_dB).astype(np.float32)

    return L_corr, A_corr, B_corr
