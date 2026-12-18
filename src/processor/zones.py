import os
import gc
import tempfile
from pathlib import Path
import cv2
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

_REMBG_SESSION = None

def get_rembg_session():
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        import onnxruntime as ort
        from rembg import new_session

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _REMBG_SESSION = new_session("isnet-general-use", sess_options=opts)
    return _REMBG_SESSION

def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def _call_cloud_segmentation(img_bgr: np.ndarray, token: str, model_id: str) -> tuple[np.ndarray, str]:
    """
    Вызывает облачную сегментацию с передачей HF_TOKEN:
    1) Пробует официальный InferenceClient (для моделей с активным провайдером, например briaai/RMBG-2.0)
    2) Если модель хостится на HF Spaces (ZhengPeng7/BiRefNet) — вызывает Space через gradio_client с токеном.
    """
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1536.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    send_img = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "input.jpg"
        cv2.imwrite(str(in_path), send_img, [cv2.IMWRITE_JPEG_QUALITY, 94])

        # Попытка 1: Официальный InferenceClient (если выбрана модель из Inference Providers)
        if "birefnet" not in model_id.lower():
            try:
                from huggingface_hub import InferenceClient
                client = InferenceClient(token=token)
                segments = client.image_segmentation(str(in_path), model=model_id)
                if segments:
                    # Собираем маски всех объектов переднего плана (исключая 'background')
                    acc_mask = np.zeros((sh, sw), dtype=np.uint8)
                    for seg in segments:
                        lbl = str(getattr(seg, "label", "")).lower()
                        if lbl not in ("background", "bg", "wall", "floor"):
                            pil_m = getattr(seg, "mask", None)
                            if pil_m is not None:
                                m_arr = np.array(pil_m.convert("L"))
                                acc_mask = np.maximum(acc_mask, m_arr)
                    if np.any(acc_mask > 0):
                        return cv2.resize(acc_mask, (w, h), interpolation=cv2.INTER_LINEAR), f"HF Inference ({model_id})"
            except Exception:
                pass

        # Попытка 2: Облачный Space ZhengPeng7/BiRefNet с авторизацией по токену (решает 401 и 400)
        from gradio_client import Client, handle_file
        space_id = model_id if "/" in model_id else "ZhengPeng7/BiRefNet"
        g_client = Client(space_id, token=token, verbose=False)
        result = g_client.predict(
            images=handle_file(str(in_path)),
            resolution="1024x1024",
            weights_file="General",
            api_name="/image"
        )

        cutout_path = result[1] if isinstance(result, (list, tuple)) else result
        decoded = cv2.imread(str(cutout_path), cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise RuntimeError("Cloud Space не вернул файл маски")

        if decoded.ndim == 3 and decoded.shape[2] == 4:
            alpha_small = decoded[:, :, 3]
        elif decoded.ndim == 3:
            alpha_small = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
        else:
            alpha_small = decoded

        return cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR), f"Cloud Space ({space_id})"

def _run_local_isnet(img_bgr: np.ndarray) -> np.ndarray:
    from rembg import remove

    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1024.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    small_bgr = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

    alpha_small = remove(
        small_rgb,
        session=get_rembg_session(),
        only_mask=True,
        post_process_mask=True
    )
    if alpha_small.ndim == 3:
        alpha_small = alpha_small[:, :, 0]
    return cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)

def segment_three_zones(
    img: np.ndarray,
    device_padding: int = 3,
    audit_info: dict | None = None,
    seg_mode: int = 0,
    hf_token: str = "",
    hf_model: str = "ZhengPeng7/BiRefNet"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    alpha_full = None
    source_label = ""

    if seg_mode in (0, 1):
        if not hf_token:
            if seg_mode == 1:
                raise RuntimeError("Не указан HF_TOKEN в настройках или в env/.env!")
            source_label = "Local isnet (нет токена HF)"
        else:
            try:
                alpha_full, source_label = _call_cloud_segmentation(img, hf_token, hf_model)
            except Exception as e:
                if seg_mode == 1:
                    raise RuntimeError(f"Ошибка облачного API: {e}")
                source_label = f"Local fallback ({str(e)[:75]})"

    if alpha_full is None:
        alpha_full = _run_local_isnet(img)
        if not source_label:
            source_label = "Local isnet-general-use"

    raw_dev = np.where(alpha_full >= 110, 255, 0).astype(np.uint8)
    del alpha_full

    min_obj_area = max(500, int(w * h * 0.0001))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_dev, connectivity=8)
    valid_labels = np.zeros(num_labels, dtype=np.uint8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels[1:] = np.where(areas > min_obj_area, 255, 0)
    clean_dev = valid_labels[labels]

    inv_dev = cv2.bitwise_not(clean_dev)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(inv_dev, ff_mask, (0, 0), 128)
    interior_holes = np.where(inv_dev == 255, 255, 0).astype(np.uint8)
    clean_dev = cv2.bitwise_or(clean_dev, interior_holes)

    pad = max(1, min(int(device_padding), 12))
    device_mask = cv2.dilate(clean_dev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))

    if audit_info is not None:
        audit_info["mask_boundary_test"] = f"{source_label} (pad={pad}px)"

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
