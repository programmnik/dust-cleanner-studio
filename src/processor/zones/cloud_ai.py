import os
import tempfile
from pathlib import Path
import cv2
import numpy as np

def _extract_alpha_from_gradio_result(result) -> np.ndarray | None:
    candidates = []
    if isinstance(result, (list, tuple)):
        candidates.extend(reversed(result))
    elif isinstance(result, dict):
        candidates.extend(result.values())
    else:
        candidates.append(result)

    for item in candidates:
        path_str = item.get("path") if isinstance(item, dict) else str(item)
        if not path_str or not os.path.exists(path_str):
            continue
        decoded = cv2.imread(path_str, cv2.IMREAD_UNCHANGED)
        if decoded is None:
            continue
        if decoded.ndim == 3 and decoded.shape[2] == 4:
            return decoded[:, :, 3]
        if decoded.ndim == 3:
            gray = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
            if np.std(decoded[:, :, 0].astype(float) - decoded[:, :, 2].astype(float)) < 2.0:
                return gray
        elif decoded.ndim == 2:
            return decoded
    return None

def call_cloud_segmentation(img_bgr: np.ndarray, token: str, preferred_id: str) -> tuple[np.ndarray, str]:
    from huggingface_hub import HfApi
    from gradio_client import Client, handle_file

    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1440.0 / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    send_img = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    api = HfApi(token=token)
    candidate_spaces = []

    for fixed in [preferred_id, "ZhengPeng7/BiRefNet_demo", "briaai/BRIA-RMBG-2.0", "not-lain/background-removal"]:
        if fixed and "/" in fixed and fixed not in candidate_spaces:
            candidate_spaces.append(fixed)

    for query in ("birefnet", "rmbg"):
        try:
            for sp in api.list_spaces(search=query, sort="likes", direction=-1, limit=6):
                runtime = getattr(sp, "runtime", None)
                stage = getattr(runtime, "stage", "") if runtime else ""
                if stage == "RUNNING" and sp.id not in candidate_spaces:
                    candidate_spaces.append(sp.id)
        except Exception:
            pass

    last_err = "Нет запущенных Spaces"
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "input.jpg"
        cv2.imwrite(str(in_path), send_img, [cv2.IMWRITE_JPEG_QUALITY, 94])

        for space_id in candidate_spaces[:6]:
            try:
                client = Client(space_id, token=token, verbose=False)
                info = client.view_api(return_format="dict")
                endpoints = list(info.get("named_endpoints", {}).keys())
                if not endpoints:
                    continue

                target_ep = endpoints[0]
                for ep in endpoints:
                    if any(k in ep.lower() for k in ("image", "predict", "run", "segment", "remove")):
                        target_ep = ep
                        break

                ep_params = info["named_endpoints"][target_ep].get("parameters", [])
                kwargs = {}
                for p in ep_params:
                    pname = p.get("parameter_name") or p.get("label")
                    p_type = str(p.get("python_type", {}).get("type", ""))
                    if "filepath" in p_type or "Image" in str(p.get("component", "")):
                        kwargs[pname] = handle_file(str(in_path))
                    elif p.get("parameter_has_default"):
                        kwargs[pname] = p.get("parameter_default")

                res = client.predict(**kwargs, api_name=target_ep)
                alpha_small = _extract_alpha_from_gradio_result(res)
                if alpha_small is not None and np.any(alpha_small > 0):
                    alpha_full = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)
                    return alpha_full, f"Cloud Space ({space_id})"
            except Exception as e:
                last_err = f"{space_id}: {str(e)[:50]}"
                continue

    raise RuntimeError(last_err)
