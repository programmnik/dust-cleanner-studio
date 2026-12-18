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

def request_ai_detections(server_url: str, img_bgr: np.ndarray, dev_mask: np.ndarray, sens: int = 65) -> list[dict]:
    url = server_url.strip().rstrip("/")
    if not url:
        return []
    try:
        _, img_enc = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        _, msk_enc = cv2.imencode(".png", dev_mask)
        body, ctype = _encode_multipart(
            {"sensitivity": sens},
            {"image": ("img.jpg", img_enc.tobytes(), "image/jpeg"), "mask": ("mask.png", msk_enc.tobytes(), "image/png")}
        )
        req = urllib.request.Request(f"{url}/ai_detect", data=body, headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("defects", []) if data.get("status") == "ok" else []
    except Exception:
        return []

def request_ai_patch_review(server_url: str, before_roi: np.ndarray, after_roi: np.ndarray, roi_dev: np.ndarray) -> dict:
    url = server_url.strip().rstrip("/")
    if not url:
        return {"action": "accept"}
    try:
        _, b_enc = cv2.imencode(".jpg", before_roi, [cv2.IMWRITE_JPEG_QUALITY, 92])
        _, a_enc = cv2.imencode(".jpg", after_roi, [cv2.IMWRITE_JPEG_QUALITY, 92])
        _, m_enc = cv2.imencode(".png", roi_dev)
        body, ctype = _encode_multipart(
            {},
            {
                "before": ("b.jpg", b_enc.tobytes(), "image/jpeg"),
                "after": ("a.jpg", a_enc.tobytes(), "image/jpeg"),
                "mask": ("m.png", m_enc.tobytes(), "image/png"),
            }
        )
        req = urllib.request.Request(f"{url}/ai_review", data=body, headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=8) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {"action": "accept"}
