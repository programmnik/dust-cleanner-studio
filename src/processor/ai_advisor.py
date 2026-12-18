import cv2
import numpy as np
import urllib.request
import json

def _encode_multipart(fields: dict, files: dict) -> tuple[bytes, str]:
    boundary = "----DustCleanerBoundary7MA4YWxkTrZu0gW"
    lines = []
    for k, v in fields.items():
        lines.extend([f"--{boundary}".encode(), f'Content-Disposition: form-data; name="{k}"'.encode(), b"", str(v).encode()])
    for k, (fname, data, ctype) in files.items():
        lines.extend([f"--{boundary}".encode(), f'Content-Disposition: form-data; name="{k}"; filename="{fname}"'.encode(), f"Content-Type: {ctype}".encode(), b"", data])
    lines.append(f"--{boundary}--".encode())
    return b"\r\n".join(lines) + b"\r\n", f"multipart/form-data; boundary={boundary}"

def request_ai_detections(server_url: str, img_bgr: np.ndarray, dev_mask: np.ndarray, sens: int = 65, min_area: int = 5) -> tuple[list[dict], str]:
    url = server_url.strip().rstrip("/")
    if not url:
        return [], "AI-детектор ПК: не задан локальный URL"
    try:
        h, w = img_bgr.shape[:2]
        scale = min(1.0, 2048.0 / max(h, w))
        if scale < 1.0:
            sw, sh = int(w * scale), int(h * scale)
            s_img = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            s_msk = cv2.resize(dev_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        else:
            s_img, s_msk = img_bgr, dev_mask

        _, img_enc = cv2.imencode(".jpg", s_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        _, msk_enc = cv2.imencode(".png", s_msk)
        body, ctype = _encode_multipart(
            {"sensitivity": sens, "min_area": max(2, int(min_area * scale * scale))},
            {"image": ("img.jpg", img_enc.tobytes(), "image/jpeg"), "mask": ("mask.png", msk_enc.tobytes(), "image/png")}
        )
        req = urllib.request.Request(f"{url}/ai_detect", data=body, headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("status") != "ok":
                return [], f"ПК AI-детектор: ошибка {data}"
            items = data.get("defects", [])
            inv = 1.0 / scale
            for d in items:
                d["cx"] = int(round(d["cx"] * inv))
                d["cy"] = int(round(d["cy"] * inv))
                d["radius"] = max(4, int(round(d["radius"] * inv)))
                x1, y1, x2, y2 = d["bbox"]
                d["bbox"] = [int(x1 * inv), int(y1 * inv), min(w, int(x2 * inv)), min(h, int(y2 * inv))]
            return items, f"ПК AI-детектор ({url}, sens={sens}%): {len(items)} целей"
    except Exception as e:
        return [], f"ПК AI-детектор недоступен ({url}): {e}"

def request_ai_patch_review(server_url: str, before_roi: np.ndarray, after_roi: np.ndarray, roi_dev: np.ndarray, seam_lim: float = 3.2, res_lim: float = 4.5) -> dict:
    url = server_url.strip().rstrip("/")
    if not url:
        return {"action": "accept", "reason": "no_url"}
    try:
        _, b_enc = cv2.imencode(".jpg", before_roi, [cv2.IMWRITE_JPEG_QUALITY, 90])
        _, a_enc = cv2.imencode(".jpg", after_roi, [cv2.IMWRITE_JPEG_QUALITY, 90])
        _, m_enc = cv2.imencode(".png", roi_dev)
        body, ctype = _encode_multipart(
            {"seam_lim": seam_lim, "res_lim": res_lim},
            {"before": ("b.jpg", b_enc.tobytes(), "image/jpeg"), "after": ("a.jpg", a_enc.tobytes(), "image/jpeg"), "mask": ("m.png", m_enc.tobytes(), "image/png")}
        )
        req = urllib.request.Request(f"{url}/ai_review", data=body, headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=8) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return {"action": "accept", "reason": f"lan_offline({e})"}
