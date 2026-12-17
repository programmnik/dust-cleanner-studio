import gc
import cv2
import numpy as np
import math
import random
from pathlib import Path
from .zones import adjust_gamma, segment_three_zones
from .detector import find_closed_gradient_anomalies
from .healer import peel_clean_defect, draw_brush_cursor

def process_single_image(task_data: dict) -> dict:
    # Жестко ограничиваем OpenCV 1 потоком внутри воркера, чтобы 1 процесс работал только над 1 фото
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)

    input_path = Path(task_data["input_path"])
    output_dir = Path(task_data["output_dir"])
    record_video = task_data["record_video"]
    gamma_val = float(task_data.get("gamma", 0.40))
    device_padding = max(5, int(task_data.get("padding", 6)))

    img = cv2.imread(str(input_path))
    if img is None:
        return {"file": input_path.name, "status": "error", "msg": "Не удалось открыть файл"}

    h, w = img.shape[:2]
    device_mask, shadow_mask, open_bg_mask = segment_three_zones(img, device_padding=device_padding)
    visited_mask = np.zeros((h, w), dtype=np.uint8)

    working_img = img.copy()
    scale = min(1.0, 1280.0 / max(w, h))
    vw, vh = int(w * scale), int(h * scale)
    video_writer = None

    def write_frame(frame_img: np.ndarray, label: str = "", cursor: tuple = None):
        if not video_writer:
            return
        vis = cv2.resize(frame_img, (vw, vh), interpolation=cv2.INTER_AREA)
        if label:
            cv2.putText(vis, label, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        if cursor:
            cx, cy, r, active = cursor
            draw_brush_cursor(vis, int(cx * scale), int(cy * scale), max(3, int(r * scale)), active=active)
        video_writer.write(vis)

    if record_video:
        video_path = output_dir / f"{input_path.stem}_report.mp4"
        video_writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (vw, vh))
        for step in range(12):
            g = 1.0 - (1.0 - gamma_val) * (step / 11.0)
            write_frame(adjust_gamma(working_img, g), f"Gamma: {g:.2f}")

    curr_x, curr_y = w // 2, h // 2
    total_cleaned, passes_done, max_passes = 0, 0, 5
    small_brush_r = 4

    for pass_idx in range(1, max_passes + 1):
        defects = find_closed_gradient_anomalies(
            working_img, device_mask, shadow_mask, open_bg_mask,
            gamma=gamma_val, pass_idx=pass_idx, visited_mask=visited_mask
        )
        if not defects:
            break

        passes_done = pass_idx
        total_cleaned += len(defects)
        pass_label = f"Pass {pass_idx}/{max_passes} (new defects: {len(defects)})"

        for defect in defects:
            sx, sy, radius = defect["cx"], defect["cy"], defect["radius"]
            edge_x = sx + int(radius * 0.7)
            edge_y = sy

            if record_video:
                steps = max(2, min(5, int(math.hypot(edge_x - curr_x, edge_y - curr_y) / 150)))
                cx = (curr_x + edge_x) // 2 + random.randint(-20, 20)
                cy = (curr_y + edge_y) // 2 + random.randint(-20, 20)
                for f in range(1, steps + 1):
                    t = f / steps
                    bx = int((1 - t)**2 * curr_x + 2 * (1 - t) * t * cx + t**2 * edge_x)
                    by = int((1 - t)**2 * curr_y + 2 * (1 - t) * t * cy + t**2 * edge_y)
                    write_frame(adjust_gamma(working_img, gamma_val), pass_label, (bx, by, small_brush_r, False))

            peel_clean_defect(
                working_img,
                defect,
                device_mask,
                gamma_val,
                write_frame if record_video else None,
                pass_label
            )

            bx1, by1, bx2, by2 = defect["bbox"]
            visited_mask[by1:by2, bx1:bx2] = cv2.bitwise_or(
                visited_mask[by1:by2, bx1:bx2],
                defect["local_mask"]
            )
            curr_x, curr_y = sx, sy

        del defects
        gc.collect()

    if record_video:
        for step in range(12):
            g = gamma_val + (1.0 - gamma_val) * (step / 11.0)
            write_frame(adjust_gamma(working_img, g))
        for _ in range(25):
            write_frame(working_img)
        video_writer.release()

    cv2.imwrite(str(output_dir / input_path.name), working_img, [cv2.IMWRITE_JPEG_QUALITY, 98])
    del img, working_img, device_mask, shadow_mask, open_bg_mask, visited_mask
    gc.collect()

    return {
        "file": input_path.name,
        "status": "ok",
        "spots_removed": f"{total_cleaned} пятен/пылинок (проходов: {passes_done})",
        "video": record_video
    }
