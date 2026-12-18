import gc
import cv2
import math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .zones import adjust_gamma, segment_three_zones, render_mask_preview
from .corners import smudge_corner_triangles
from .detector import build_cleaning_plan
from .healer import execute_instruction_with_verify, draw_brush_cursor

def _save_debug_report(img, device_mask, plan, dbg, output_dir, stem):
    preview = render_mask_preview(img, device_mask, plan)
    raw_comb = dbg.pop("raw_combined_mask", None)
    if raw_comb is not None:
        yel = preview.copy()
        yel[raw_comb > 0] = (0, 255, 255)
        preview = cv2.addWeighted(yel, 0.45, preview, 0.55, 0)
    cv2.imwrite(str(output_dir / f"{stem}_mask_preview.jpg"), preview, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lines = [f"=== DEBUG REPORT: {stem} ==="] + [f"{k}: {v}" for k, v in dbg.items()]
    lines.append(f"final_plan_count: {len(plan)}")
    for item in plan[:15]:
        lines.append(f"  - ({item.cx}, {item.cy}) area={item.area:.1f} contrast={item.contrast:.2f} near={item.near_device}")
    (output_dir / f"{stem}_debug.txt").write_text("\n".join(lines), encoding="utf-8")

def process_single_image(task_data: dict) -> dict:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    input_path, output_dir = Path(task_data["input_path"]), Path(task_data["output_dir"])
    record_video, gamma_val = task_data["record_video"], float(task_data.get("gamma", 0.40))
    save_logs = bool(task_data.get("save_debug_logs", False))
    img = cv2.imread(str(input_path))
    if img is None:
        return {"file": input_path.name, "status": "error", "msg": "Не удалось открыть файл"}

    h, w = img.shape[:2]
    mask_audit = {}
    device_mask, shadow_mask, open_bg_mask = segment_three_zones(
        img, device_padding=max(1, int(task_data.get("padding", 6))), audit_info=mask_audit,
        seg_mode=int(task_data.get("seg_mode", 0)), bg_confidence=int(task_data.get("bg_confidence", 96)),
        lan_server_url=task_data.get("lan_server_url", "")
    )

    if task_data.get("mask_preview_only", False):
        dbg = dict(mask_audit)
        plan = build_cleaning_plan(img, device_mask, gamma=gamma_val, pass_idx=1, debug_stats=dbg)
        _save_debug_report(img, device_mask, plan, dbg, output_dir, input_path.stem)
        gc.collect()
        return {"file": input_path.name, "status": "ok", "spots_removed": f"Лог: {input_path.stem}_debug.txt | Найдено: {len(plan)}", "video": False}

    working_img = img.copy()
    scale = min(1.0, 1280.0 / max(w, h))
    vw, vh = int(w * scale), int(h * scale)
    writer = cv2.VideoWriter(str(output_dir / f"{input_path.stem}_report.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (vw, vh)) if record_video else None

    def write_frame(frame_img, label="", cursor=None):
        if not writer:
            return
        vis = cv2.resize(frame_img, (vw, vh), interpolation=cv2.INTER_AREA)
        if label:
            cv2.putText(vis, label, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        if cursor:
            draw_brush_cursor(vis, int(cursor[0] * scale), int(cursor[1] * scale), max(2, int(cursor[2] * scale)), active=cursor[3])
        writer.write(vis)

    corners_cleaned = smudge_corner_triangles(working_img, device_mask, gamma_val, write_frame if record_video else None)
    current_plan = build_cleaning_plan(working_img, device_mask, gamma=gamma_val, pass_idx=1)
    max_ops = max(30, len(current_plan)) * 5
    curr_x, curr_y, total_cleaned, total_ops, passes_done = w // 2, h // 2, 0, 0, 0
    w_logs = [f"=== WORKER LOG: {input_path.name} ===", f"initial_plan={len(current_plan)}, max_ops={max_ops}"]

    with ThreadPoolExecutor(max_workers=1) as pool:
        for pass_idx in range(1, 5):
            if not current_plan or total_ops >= max_ops:
                break
            passes_done = pass_idx
            lbl = f"Pass {pass_idx}/4 (plan: {len(current_plan)}, limit: {max_ops})"
            if save_logs:
                w_logs.append(f"Pass {pass_idx}: targets={len(current_plan)}, ops_before={total_ops}")
            for instr in current_plan:
                if total_ops >= max_ops:
                    if save_logs:
                        w_logs.append(f"  STOPPED BY max_ops={max_ops} at ({instr.cx}, {instr.cy})")
                    break
                sx = instr.cx + int(math.cos(instr.entry_angle) * instr.radius * 0.8)
                sy = instr.cy + int(math.sin(instr.entry_angle) * instr.radius * 0.8)
                if record_video:
                    for f in range(1, 4):
                        t = f / 3.0
                        write_frame(adjust_gamma(working_img, gamma_val), lbl, (int(curr_x + (sx - curr_x) * t), int(curr_y + (sy - curr_y) * t), instr.brush_radius, False))
                attempts = execute_instruction_with_verify(working_img, instr, device_mask, gamma_val, write_frame if record_video else None, lbl)
                total_cleaned += 1
                total_ops += max(1, attempts)
                curr_x, curr_y = instr.cx, instr.cy

            if pass_idx < 4 and total_ops < max_ops:
                current_plan = pool.submit(build_cleaning_plan, working_img.copy(), device_mask, gamma_val, pass_idx + 1, None).result()
            else:
                current_plan = []
            gc.collect()

    if save_logs:
        w_logs.append(f"DONE: cleaned={total_cleaned}, passes={passes_done}, ops={total_ops}/{max_ops}")
        (output_dir / f"{input_path.stem}_worker_log.txt").write_text("\n".join(w_logs), encoding="utf-8")

    if writer:
        for _ in range(20):
            write_frame(working_img)
        writer.release()

    cv2.imwrite(str(output_dir / input_path.name), working_img, [cv2.IMWRITE_JPEG_QUALITY, 98])
    del img, working_img, device_mask, shadow_mask, open_bg_mask
    gc.collect()
    return {"file": input_path.name, "status": "ok", "spots_removed": f"{total_cleaned} пятен (углов: {corners_cleaned}, проходов: {passes_done}, опер: {total_ops}/{max_ops})", "video": record_video}
