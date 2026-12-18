import cv2
import numpy as np

def build_near_mouse_reference(
    roi_img: np.ndarray, work_mask: np.ndarray, roi_dev: np.ndarray,
    method: int, donor_r: int, halo_px: int
) -> np.ndarray:
    """
    Бережный реставратор для зоны тени возле мыши и проводов:
    использует только локальную изофоту (INPAINT_NS) без выбеливания тени плоскостью стола.
    """
    donor_ban = cv2.dilate(roi_dev, np.ones((7, 7), np.uint8))
    near_ring = cv2.dilate(work_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    near_ring = cv2.bitwise_and(near_ring, cv2.bitwise_not(work_mask))
    near_ring = cv2.bitwise_and(near_ring, cv2.bitwise_not(donor_ban))

    temp_src = roi_img.copy()
    if np.any(donor_ban > 0) and np.any(near_ring > 0):
        temp_src[donor_ban > 0] = np.median(roi_img[near_ring > 0], axis=0).astype(np.uint8)

    inpaint_r = max(3, min(8, donor_r))
    flag = cv2.INPAINT_TELEA if method == 1 else cv2.INPAINT_NS
    healed = cv2.inpaint(temp_src, work_mask, inpaint_r, flag)
    return np.where(work_mask[:, :, None] > 0, healed, roi_img)
