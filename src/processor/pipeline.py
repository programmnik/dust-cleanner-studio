import gc
import cv2
import numpy as np
import math
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .zones import adjust_gamma, segment_three_zones, render_mask_preview
from .corners import smudge_corner_triangles
from .detector import TaskInstruction, build_cleaning_plan
from .healer import execute_instruction_with_verify, draw_brush_cursor

def process_single_image(task_data: dict) -> dict:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)

    input_path = Path(task_data["input_path"])
    output_dir = Path(task_data["output_dir"])
    record_video = task_data["record_video"]
    mask_preview_only = task_data.get("mask_preview_only", False)
    gamma_val = float(task_data.get("gamma", 0.40))
    device_padding = max(1, int(task_data.get("padding", 2)))

    img = cv2.imread(str(input_path))
    if img is None:
        return {"file": input_path.name, "status": "error", "msg": "Не удалось открыть файл"}

    h, w = img.shape[:2]
    mask_audit = {}; device_mask, shadow_mask, open_bg_mask = segment_three_zones(img, device_padding=device_padding, audit_info=mask_audit, seg_mode=int(task_data.get("seg_mode", 0)), hf_token=task_data.get("hf_token", ""), hf_model=task_data.get("hf_model", "ZhengPeng7/BiRefNet_demo"), bg_confidence=int(task_data.get("bg_confidence", 94)))

    if mask_preview_only:
        dbg = dict(mask_audit)
        plan = build_cleaning_plan(img, device_mask, gamma=gamma_val, pass_idx=1, debug_stats=dbg)
        preview_img = render_mask_preview(img, device_mask, plan)

        # Подсвечиваем жёлтым цветом сырую карту детектора (до фильтров), чтобы видеть всё, что он заметил
        raw_comb = dbg.pop("raw_combined_mask", None)
        if raw_comb is not None:
            yellow_overlay = preview_img.copy()
            yellow_overlay[raw_comb > 0] = (0, 255, 255)
            preview_img = cv2.addWeighted(yellow_overlay, 0.45, preview_img, 0.55, 0)

        rev_tag = "_REVIEW" if mask_audit.get("needs_human_review") else ""
        out_preview = output_dir / f"{input_path.stem}{rev_tag}_mask_preview.jpg"
        cv2.imwrite(str(out_preview), preview_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Записываем детальную телеметрию в текстовый файл
        out_txt = output_dir / f"{input_path.stem}_debug.txt"
        lines = [f"=== DEBUG REPORT: {input_path.name} ==="]
        for k, v in dbg.items():
            lines.append(f"{k}: {v}")
        lines.append(f"final_plan_count: {len(plan)}")
        if plan:
            lines.append("top_10_largest_spots (cx, cy, area, contrast, near_device):")
            for item in plan[:10]:
                lines.append(f"  - ({item.cx}, {item.cy}) area={item.area:.1f} contrast={item.contrast:.2f} near={item.near_device}")
        out_txt.write_text("\n".join(lines), encoding="utf-8")

        del img, preview_img, device_mask, shadow_mask, open_bg_mask
        gc.collect()
        return {
            "file": input_path.name,
            "status": "ok",
            "spots_removed": f"Лог: {out_txt.name} | Найдено: {len(plan)} (отсеяно по контрасту: {dbg.get('drop_low_ring_contrast', 0)})",
            "video": False
        }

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
            draw_brush_cursor(vis, int(cx * scale), int(cy * scale), max(2, int(r * scale)), active=active)
        video_writer.write(vis)

    if record_video:
        video_path = output_dir / f"{input_path.stem}_report.mp4"
        video_writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (vw, vh))
        for step in range(12):
            g = 1.0 - (1.0 - gamma_val) * (step / 11.0)
            write_frame(adjust_gamma(working_img, g), f"Gamma: {g:.2f}")

    corners_cleaned = smudge_corner_triangles(
        working_img,
        device_mask,
        gamma_val,
        write_frame if record_video else None
    )

    initial_plan = build_cleaning_plan(working_img, device_mask, gamma=gamma_val, pass_idx=1)
    initial_estimate = max(10, len(initial_plan))
    max_total_operations = initial_estimate * 3

    curr_x, curr_y = w // 2, h // 2
    total_cleaned = 0
    total_operations = 0
    passes_done = 0
    max_passes = 5

    with ThreadPoolExecutor(max_workers=1) as detector_pool:
        current_plan = initial_plan

        for pass_idx in range(1, max_passes + 1):
            if not current_plan or total_operations >= max_total_operations:
                break

            passes_done = pass_idx
            pass_label = f"Pass {pass_idx}/{max_passes} (plan: {len(current_plan)}, limit: {max_total_operations})"

            for instr in current_plan:
                if total_operations >= max_total_operations:
                    break

                start_x = instr.cx + int(math.cos(instr.entry_angle) * instr.radius * 0.8)
                start_y = instr.cy + int(math.sin(instr.entry_angle) * instr.radius * 0.8)

                if record_video:
                    steps = max(2, min(5, int(math.hypot(start_x - curr_x, start_y - curr_y) / 150)))
                    cx = (curr_x + start_x) // 2 + random.randint(-20, 20)
                    cy = (curr_y + start_y) // 2 + random.randint(-20, 20)
                    for f in range(1, steps + 1):
                        t = f / steps
                        bx = int((1 - t)**2 * curr_x + 2 * (1 - t) * t * cx + t**2 * start_x)
                        by = int((1 - t)**2 * curr_y + 2 * (1 - t) * t * cy + t**2 * start_y)
                        write_frame(adjust_gamma(working_img, gamma_val), pass_label, (bx, by, instr.brush_radius, False))

                attempts = execute_instruction_with_verify(
                    working_img,
                    instr,
                    device_mask,
                    gamma_val,
                    write_frame if record_video else None,
                    pass_label
                )

                total_cleaned += 1
                total_operations += max(1, attempts)

                bx1, by1, bx2, by2 = instr.bbox
                visited_mask[by1:by2, bx1:bx2] = cv2.bitwise_or(
                    visited_mask[by1:by2, bx1:bx2],
                    instr.local_mask
                )
                curr_x, curr_y = instr.cx, instr.cy

            if pass_idx < max_passes and total_operations < max_total_operations:
                future_next = detector_pool.submit(
                    build_cleaning_plan,
                    working_img.copy(),
                    device_mask,
                    gamma_val,
                    pass_idx + 1,
                    visited_mask.copy()
                )
                current_plan = future_next.result()
            else:
                current_plan = []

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
        "spots_removed": f"{total_cleaned} пятен (углов: {corners_cleaned}, проходов: {passes_done})" + (" ⚠ ПРОВЕРИТЬ ГРАНИЦУ (БЛИК)" if mask_audit.get("needs_human_review") else ""),
        "video": record_video
    }
