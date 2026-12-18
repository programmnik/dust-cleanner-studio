import gc
import cv2
import numpy as np
from .cloud_ai import call_lan_server
from .local_ai import run_local_fallback

def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def segment_three_zones(
    img: np.ndarray,
    device_padding: int = 6,
    audit_info: dict | None = None,
    seg_mode: int = 0,
    hf_token: str = "",
    hf_model: str = "",
    bg_confidence: int = 96,
    lan_server_url: str = ""
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    alpha_full = None
    source_label = ""

    if not lan_server_url:
        from pathlib import Path
        env_p = Path(__file__).resolve().parents[3] / "env" / ".env"
        if env_p.is_file():
            for ln in env_p.read_text(encoding="utf-8").splitlines():
                if ln.strip().startswith("LAN_SERVER_URL="):
                    lan_server_url = ln.split("=", 1)[1].strip()
    if seg_mode in (0, 1):
        if not lan_server_url:
            if seg_mode == 0:
                raise RuntimeError("Не задан LAN_SERVER_URL в env/.env или в Настройках!")
        else:
            try:
                alpha_full, source_label = call_lan_server(img, lan_server_url, max_side=1536)
            except Exception as e:
                if seg_mode == 0:
                    raise RuntimeError(f"Сервер ПК недоступен ({lan_server_url}): {e}")
                source_label = f"LAN off ({str(e)[:40]})"

    if alpha_full is None:
        alpha_full, tag = run_local_fallback(img)
        source_label = tag if not source_label else f"{tag} [{source_label}]"

    conf = max(50, min(99, int(bg_confidence)))
    alpha_thresh = max(3, int(round(255.0 * (1.0 - conf / 100.0))))
    raw_dev = np.where(alpha_full >= alpha_thresh, 255, 0).astype(np.uint8)
    del alpha_full

    min_area = max(500, int(w * h * 0.0001))
    num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid = np.zeros(num_l, dtype=np.uint8)
    if num_l > 1:
        valid[1:] = np.where(stats[1:, cv2.CC_STAT_AREA] > min_area, 255, 0)
    clean_dev = valid[lbls]

    inv_dev = cv2.bitwise_not(clean_dev)
    cv2.floodFill(inv_dev, np.zeros((h + 2, w + 2), dtype=np.uint8), (0, 0), 128)
    clean_dev = cv2.bitwise_or(clean_dev, np.where(inv_dev == 255, 255, 0).astype(np.uint8))

    pad = max(1, min(int(device_padding), 25))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    if audit_info is not None:
        audit_info["mask_boundary_test"] = f"{source_label} | conf={conf}% (alpha>={alpha_thresh}, pad={pad}px)"
        audit_info["needs_human_review"] = False

    sh_span = max(120, int(max(w, h) * 0.055))
    sh_k = (sh_span // 2) * 2 + 1
    near_dev = cv2.dilate(device_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sh_k, sh_k)))
    shadow_mask = cv2.bitwise_and(near_dev, cv2.bitwise_not(device_mask))
    open_bg_mask = cv2.bitwise_and(cv2.bitwise_not(near_dev), cv2.bitwise_not(device_mask))

    gc.collect()
    return device_mask, shadow_mask, open_bg_mask

def render_mask_preview(img: np.ndarray, device_mask: np.ndarray, defects: list = None) -> np.ndarray:
    preview = img.copy()
    blended = cv2.addWeighted(np.zeros_like(preview), 0.50, preview, 0.50, 0)
    preview = np.where(device_mask[:, :, None] > 0, blended, preview)
    cnts, _ = cv2.findContours(device_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, cnts, -1, (0, 255, 0), 2, cv2.LINE_AA)
    if defects:
        for d in defects:
            cx = d.cx if hasattr(d, "cx") else d["cx"]
            cy = d.cy if hasattr(d, "cy") else d["cy"]
            r = d.radius if hasattr(d, "radius") else d["radius"]
            cv2.circle(preview, (cx, cy), max(4, r), (0, 0, 255), 2, cv2.LINE_AA)
    return preview
