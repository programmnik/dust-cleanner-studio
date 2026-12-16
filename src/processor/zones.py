import cv2
import numpy as np

_REMBG_SESSION = None


def get_rembg_session():
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        from rembg import new_session
        _REMBG_SESSION = new_session("u2net")
    return _REMBG_SESSION


def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)


def segment_three_zones(img: np.ndarray, device_padding: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    1. device_mask (255 = мышь + кабель, трогать запрещено)
    2. shadow_mask (255 = полутень вокруг мыши, хирургический режим)
    3. open_bg_mask (255 = открытый фон, агрессивный поиск пятен и пыли)
    """
    from rembg import remove

    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgba = remove(rgb, session=get_rembg_session(), only_mask=True)
    if rgba.ndim == 3:
        rgba = rgba[:, :, 0]

    raw_dev = np.where(rgba > 40, 255, 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    clean_dev = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 500:
            clean_dev[labels == i] = 255

    pad = max(10, int(device_padding))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    near_dev = cv2.dilate(device_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (191, 191)))
    shadow_mask = cv2.bitwise_and(near_dev, cv2.bitwise_not(device_mask))
    open_bg_mask = cv2.bitwise_and(cv2.bitwise_not(near_dev), cv2.bitwise_not(device_mask))

    return device_mask, shadow_mask, open_bg_mask
