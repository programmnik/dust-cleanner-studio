import os
import gc
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np

def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def _run_birefnet_isolated(small_bgr: np.ndarray) -> np.ndarray:
    """
    Запускает высокоточную BiRefNet-general-lite в отдельном процессе ОС:
    сразу после получения маски процесс завершается и 100% её ОЗУ возвращается системе.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "in.png"
        out_path = Path(tmpdir) / "out.png"
        cv2.imwrite(str(in_path), small_bgr)

        code = (
            "import os, cv2, onnxruntime as ort; "
            "os.environ['OMP_NUM_THREADS']='1'; "
            "from rembg import new_session, remove; "
            "opts = ort.SessionOptions(); opts.intra_op_num_threads=1; opts.inter_op_num_threads=1; "
            "sess = new_session('birefnet-general-lite', sess_options=opts); "
            f"img = cv2.cvtColor(cv2.imread(r'{in_path}'), cv2.COLOR_BGR2RGB); "
            "mask = remove(img, session=sess, only_mask=True); "
            f"cv2.imwrite(r'{out_path}', mask)"
        )
        subprocess.run([sys.executable, "-c", code], check=True)
        alpha = cv2.imread(str(out_path), cv2.IMREAD_GRAYSCALE)
        if alpha is None:
            raise RuntimeError("BiRefNet не вернула маску")
        return alpha

def segment_three_zones(img: np.ndarray, device_padding: int = 3, audit_info: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    # Высокое разрешение 1280px для максимальной точности граней и проводов
    scale = min(1.0, 1280.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    small_bgr = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)

    alpha_small = _run_birefnet_isolated(small_bgr)
    del small_bgr
    gc.collect()

    alpha_full = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LANCZOS4)
    del alpha_small

    # Точный порог BiRefNet (90) захватывает светло-серые скосы и фаски без заезда на корпус
    raw_dev = np.where(alpha_full >= 90, 255, 0).astype(np.uint8)
    del alpha_full

    min_obj_area = max(500, int(w * h * 0.0001))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > min_obj_area, 255, 0)
    clean_dev = valid_labels[labels]

    # Заливаем только замкнутые внутренние полости корпуса
    inv_dev = cv2.bitwise_not(clean_dev)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(inv_dev, ff_mask, (0, 0), 128)
    interior_holes = np.where(inv_dev == 255, 255, 0).astype(np.uint8)
    clean_dev = cv2.bitwise_or(clean_dev, interior_holes)

    # Сглаживаем только микроступеньки (5x5), сохраняя идеальную геометрию BiRefNet
    clean_dev = cv2.GaussianBlur(clean_dev, (5, 5), 0)
    clean_dev = np.where(clean_dev >= 128, 255, 0).astype(np.uint8)

    pad = max(2, min(int(device_padding), 6))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    if audit_info is not None:
        audit_info["mask_boundary_test"] = f"BiRefNet-lite isolated 1280px (pad={pad}px)"

    shadow_span = max(120, int(max(w, h) * 0.055))
    sh_k = (shadow_span // 2) * 2 + 1
    near_dev = cv2.dilate(device_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sh_k, sh_k)))
    shadow_mask = cv2.bitwise_and(near_dev, cv2.bitwise_not(device_mask))
    open_bg_mask = cv2.bitwise_and(cv2.bitwise_not(near_dev), cv2.bitwise_not(device_mask))

    gc.collect()
    return device_mask, shadow_mask, open_bg_mask

def render_mask_preview(img: np.ndarray, device_mask: np.ndarray, defects: list = None) -> np.ndarray:
    preview = img.copy()
    black_layer = np.zeros_like(preview)
    blended = cv2.addWeighted(black_layer, 0.50, preview, 0.50, 0)
    preview = np.where(device_mask[:, :, None] > 0, blended, preview)

    contours, _ = cv2.findContours(device_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, (0, 255, 0), 2, cv2.LINE_AA)

    if defects:
        for d in defects:
            cx = d.cx if hasattr(d, "cx") else d["cx"]
            cy = d.cy if hasattr(d, "cy") else d["cy"]
            r = d.radius if hasattr(d, "radius") else d["radius"]
            cv2.circle(preview, (cx, cy), max(4, r), (0, 0, 255), 2, cv2.LINE_AA)

    return preview
