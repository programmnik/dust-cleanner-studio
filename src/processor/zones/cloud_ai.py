import uuid
import urllib.request
import cv2
import numpy as np

def call_lan_server(img_bgr: np.ndarray, server_url: str, max_side: int = 1536) -> tuple[np.ndarray, str]:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, float(max_side) / max(w, h))
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("Ошибка кодирования JPEG")

    base = server_url.strip().rstrip("/")
    if not base.startswith("http"):
        base = f"http://{base}"

    boundary = f"----DustBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f"Content-Disposition: form-data; name=\"max_side\"\r\n\r\n{max_side}\r\n"
        f"--{boundary}\r\n"
        f"Content-Disposition: form-data; name=\"file\"; filename=\"img.jpg\"\r\n"
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode("utf-8") + buf.tobytes() + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{base}/segment",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        png_bytes = resp.read()

    alpha_small = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if alpha_small is None:
        raise RuntimeError("Сервер вернул некорректную маску")

    return cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LANCZOS4), f"LAN Server ({base})"
