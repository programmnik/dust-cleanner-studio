import gc
import cv2
import math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .zones import adjust_gamma, segment_three_zones
from .corners import smudge_corner_triangles
from .detector import build_cleaning_plan
from .healer import execute_instruction_with_verify, draw_brush_cursor
from .debug_io import save_mask_debug_report, save_worker_log

def process_single_image(task_data: dict) -> dict:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    input_path, output_dir = Path(task_data["input_path"]), Path(task_data["output_dir"])
    record_video, gamma_val = task_data["record_video"], float(task_data.get("gamma", 0.40))
    save_logs, log_q = bool(task_data.get("save_debug_logs", False)), task_data.get("_log_q")

    def emit_step(txt: str, pct: int):
        if log_q is not None:
            try:
                log_q.put((input_path.name, txt, pct))
            except Exception:
                pass

    if not input_path.is_file():
        return {"file": input_path.name, "status": "error", "msg": "Файл не существует"}
    emit_step("1/5 Чтение кадра (5%)", 5)
    img = cv2.imread(str(input_path))
    if img is None:
        return {"file": input_path.name, "status": "error", "msg": "Не удалось открыть файл"}

    h, w = img.shape[:2]
    emit_step("2/5 Сегментация 3 зон через AI-сервер (20%)", 20)
    mask_audit = {}
    device_mask, shadow_mask, open_bg_mask = segment_three_zones(
        img, device_padding=max(1, int(task_data.get("padding", 6))), audit_info=mask_audit,
        seg_mode=int(task_data.get("seg_mode", 0)), bg_confidence=int(task_data.get("bg_confidence", 96)),
        lan_server_url=task_data.get("lan_server_url", "")
    )
    d_kw = dict(dust_sens=int(task_data.get("dust_sens", 55)), color_sens=int(task_data.get("color_sens", 68)), shadow_width_px=int(task_data.get("shadow_width_px", 150)), max_shadow_spot=int(task_data.get("max_shadow_spot", 3500)), dust_min_area=int(task_data.get("dust_min_area", 10)), broad_scale_px=int(task_data.get("broad_scale_px", 121)), broad_max_area=int(task_data.get("broad_max_area", 160000)), shadow_sens=int(task_data.get("shadow_sens", 65)), plane_z_min=int(task_data.get("plane_z_min", 145)))

    if task_data.get("mask_preview_only", False):
        emit_step("Диагностика: построение плана детектора (80%)", 80)
        dbg = dict(mask_audit)
        plan = build_cleaning_plan(img, device_mask, gamma=gamma_val, pass_idx=1, debug_stats=dbg, **d_kw)
        save_mask_debug_report(img, device_mask, plan, dbg, output_dir, input_path.stem)
        gc.collect()
        return {"file": input_path.name, "status": "ok", "spots_removed": f"Лог: {input_path.stem}_debug.txt | Найдено: {len(plan)}", "video": False}

    working_img = img.copy()
    scale = min(1.0, 1280.0 / max(w, h))
    vw, vh = int(w * scale), int(h * scale)
    writer = cv2.VideoWriter(str(output_dir / f"{input_path.stem}_report.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (vw, vh)) if record_video else None

    def write_frame(frame_img, label="", cursor=None):
        if not writer: return
        vis = cv2.resize(frame_img, (vw, vh), interpolation=cv2.INTER_AREA)
        if label: cv2.putText(vis, label, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        if cursor: draw_brush_cursor(vis, int(cursor[0] * scale), int(cursor[1] * scale), max(2, int(cursor[2] * scale)), active=cursor[3])
        writer.write(vis)

    emit_step("3/5 Сглаживание угловых засветов (35%)", 35)
    corners_cleaned = smudge_corner_triangles(working_img, device_mask, gamma_val, write_frame if record_video else None)
    emit_step("4/5 Анализ пыли и пятен детектором (45%)", 45)
    current_plan = build_cleaning_plan(working_img, device_mask, gamma=gamma_val, pass_idx=1, **d_kw)
    max_ops = min(450, max(40, len(current_plan)) * 3)
    curr_x, curr_y, total_cleaned, total_ops, passes_done = w // 2, h // 2, 0, 0, 0
    w_logs = [f"=== WORKER LOG: {input_path.name} ===", f"initial_plan={len(current_plan)}, max_ops={max_ops}"]

    with ThreadPoolExecutor(max_workers=1) as pool:
        for pass_idx in range(1, 3):
            if not current_plan or total_ops >= max_ops: break
            passes_done = pass_idx
            emit_step(f"5/5 Ретушь: проход {pass_idx}/2, целей: {len(current_plan)} ({45 + pass_idx * 20}%)", 45 + pass_idx * 20)
            lbl = f"Pass {pass_idx}/2 (plan: {len(current_plan)})"
            for instr in current_plan:
                if total_ops >= max_ops: break
                sx, sy = instr.cx + int(math.cos(instr.entry_angle) * instr.radius * 0.8), instr.cy + int(math.sin(instr.entry_angle) * instr.radius * 0.8)
                if record_video:
                    for f in range(1, 3):
                        t = f / 2.0
                        write_frame(adjust_gamma(working_img, gamma_val), lbl, (int(curr_x + (sx - curr_x) * t), int(curr_y + (sy - curr_y) * t), instr.brush_radius, False))
                attempts = execute_instruction_with_verify(working_img, instr, device_mask, gamma_val, write_frame if record_video else None, lbl, w_cfg=task_data)
                total_cleaned += 1; total_ops += max(1, attempts); curr_x, curr_y = instr.cx, instr.cy
            current_plan = pool.submit(lambda: build_cleaning_plan(working_img.copy(), device_mask, gamma_val, pass_idx + 1, None, None, **d_kw)).result() if (pass_idx < 2 and total_ops < max_ops) else []
            gc.collect()

    emit_step("Сохранение результата (95%)", 95)
    if save_logs:
        w_logs.append(f"DONE: cleaned={total_cleaned}, passes={passes_done}, ops={total_ops}/{max_ops}")
        save_worker_log(w_logs, output_dir, input_path.stem)
    if writer:
        for _ in range(15): write_frame(working_img)
        writer.release()

    cv2.imwrite(str(output_dir / input_path.name), working_img, [cv2.IMWRITE_JPEG_QUALITY, 98])
    del img, working_img, device_mask, shadow_mask, open_bg_mask
    gc.collect()
    return {"file": input_path.name, "status": "ok", "spots_removed": f"{total_cleaned} пятен (углов: {corners_cleaned}, проходов: {passes_done}, опер: {total_ops}/{max_ops})", "video": record_video}
