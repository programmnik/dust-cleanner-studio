import gc
import cv2
import math
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .zones import adjust_gamma, segment_three_zones
from .corners import smudge_corner_triangles
from .detector import build_cleaning_plan, TaskInstruction
from .ai_advisor import request_ai_detections
from .healer import execute_instruction_with_verify, draw_brush_cursor
from .debug_io import save_mask_debug_report, save_worker_log

def process_single_image(task_data: dict) -> dict:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    input_path, output_dir = Path(task_data["input_path"]), Path(task_data["output_dir"])
    record_video, gamma_val = task_data["record_video"], float(task_data.get("gamma", 0.40))
    save_logs, log_q = bool(task_data.get("save_debug_logs", False)), task_data.get("_log_q")

    def emit(txt: str, pct: int):
        if log_q is not None:
            try: log_q.put((input_path.name, txt, pct))
            except Exception: pass

    if not input_path.is_file():
        return {"file": input_path.name, "status": "error", "msg": "Файл не существует"}
    img = cv2.imread(str(input_path))
    if img is None:
        return {"file": input_path.name, "status": "error", "msg": "Не удалось открыть файл"}

    h, w = img.shape[:2]
    emit(f"1/6 Загружено ({w}x{h} px)", 8)
    mask_audit = {}
    device_mask, shadow_mask, open_bg_mask = segment_three_zones(
        img, device_padding=max(1, int(task_data.get("padding", 6))), audit_info=mask_audit,
        seg_mode=int(task_data.get("seg_mode", 0)), bg_confidence=int(task_data.get("bg_confidence", 96)),
        lan_server_url=task_data.get("lan_server_url", "")
    )
    emit(f"2/6 Маска готова: {mask_audit.get('seg_backend', 'AI')} ({mask_audit.get('device_area_pct', '?')})", 25)
    d_kw = dict(dust_sens=int(task_data.get("dust_sens", 55)), color_sens=int(task_data.get("color_sens", 68)), shadow_width_px=int(task_data.get("shadow_width_px", 150)), max_shadow_spot=int(task_data.get("max_shadow_spot", 3500)), dust_min_area=int(task_data.get("dust_min_area", 10)), broad_scale_px=int(task_data.get("broad_scale_px", 121)), broad_max_area=int(task_data.get("broad_max_area", 160000)), shadow_sens=int(task_data.get("shadow_sens", 58)), plane_z_min=int(task_data.get("plane_z_min", 155)))

    if task_data.get("mask_preview_only", False):
        dbg = dict(mask_audit)
        plan = build_cleaning_plan(img, device_mask, gamma=gamma_val, pass_idx=1, debug_stats=dbg, **d_kw)
        emit(f"Диагностика: найдено {len(plan)} целей, сохранение превью", 90)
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

    corners_cleaned = smudge_corner_triangles(working_img, device_mask, gamma_val, write_frame if record_video else None)
    emit(f"3/6 Углы проверены (сглажено: {corners_cleaned})", 34)

    ai_mode = int(task_data.get("ai_detect_mode", 1))
    current_plan = [] if ai_mode == 2 else build_cleaning_plan(working_img, device_mask, gamma=gamma_val, pass_idx=1, **d_kw)
    classic_cnt = len(current_plan)
    ai_log_msg = "отключён"
    if ai_mode in (1, 2):
        ai_items, ai_log_msg = request_ai_detections(task_data.get("lan_server_url", ""), working_img, device_mask, int(task_data.get("ai_detect_sens", 65)), int(task_data.get("ai_detect_min_area", 5)))
        for d in ai_items:
            x1, y1, x2, y2 = d["bbox"]
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            lm = np.zeros((bh, bw), dtype=np.uint8)
            cv2.ellipse(lm, (bw // 2, bh // 2), (max(1, bw // 2 - 1), max(1, bh // 2 - 1)), 0, 0, 360, 255, -1)
            current_plan.append(TaskInstruction(d["cx"], d["cy"], d["radius"], max(4, d["radius"] // 2), 0.0, 0.0, False, (x1, y1, x2, y2), lm, float(lm.size), 3.0, d["near_device"], 3, d["defect_type"]))

    emit(f"4/6 Детектор: классика={classic_cnt} | {ai_log_msg} | всего={len(current_plan)}", 45)
    max_ops = min(1500, max(120, len(current_plan)) * 4)
    curr_x, curr_y, total_cleaned, total_ops, passes_done = w // 2, h // 2, 0, 0, 0
    ai_stats = {"accept": 0, "retry": 0, "rollback": 0, "last_reason": "-"}
    w_logs = [f"=== WORKER LOG: {input_path.name} ===", f"classic={classic_cnt}, {ai_log_msg}, max_ops={max_ops}"]

    with ThreadPoolExecutor(max_workers=1) as pool:
        for pass_idx in range(1, 3):
            if not current_plan or total_ops >= max_ops: break
            passes_done, n_tot = pass_idx, max(1, len(current_plan))
            base_p, span_p = (46, 30) if pass_idx == 1 else (77, 16)
            lbl = f"Pass {pass_idx}/2 (plan: {n_tot})"
            for idx_i, instr in enumerate(current_plan):
                if total_ops >= max_ops: break
                if idx_i == 0 or (idx_i + 1) % max(1, n_tot // 3) == 0:
                    c_txt = f" | AI-критик: ok={ai_stats['accept']}, retry={ai_stats['retry']}, rollback={ai_stats['rollback']} ({ai_stats['last_reason']})" if (ai_stats["accept"] + ai_stats["retry"] + ai_stats["rollback"]) > 0 else ""
                    emit(f"5/6 Проход {pass_idx}/2: {idx_i + 1}/{n_tot} ({instr.defect_type}){c_txt}", base_p + int((idx_i / n_tot) * span_p))
                sx, sy = instr.cx + int(math.cos(instr.entry_angle) * instr.radius * 0.8), instr.cy + int(math.sin(instr.entry_angle) * instr.radius * 0.8)
                if record_video:
                    for f in range(1, 3):
                        t = f / 2.0
                        write_frame(adjust_gamma(working_img, gamma_val), lbl, (int(curr_x + (sx - curr_x) * t), int(curr_y + (sy - curr_y) * t), instr.brush_radius, False))
                try:
                    attempts = execute_instruction_with_verify(working_img, instr, device_mask, gamma_val, write_frame if record_video else None, lbl, w_cfg=task_data, ai_stats=ai_stats)
                    if save_logs:
                        w_logs.append(f"pass={pass_idx} ({instr.cx},{instr.cy}) r={instr.radius} type={instr.defect_type} near={instr.near_device} attempts={attempts} critic={ai_stats.get('last_reason', '-')}")
                    total_cleaned += 1; total_ops += max(1, attempts); curr_x, curr_y = instr.cx, instr.cy
                except Exception as step_err:
                    w_logs.append(f"WARN step ({instr.cx},{instr.cy}) {instr.defect_type}: {step_err}")
            current_plan = pool.submit(lambda: build_cleaning_plan(working_img.copy(), device_mask, gamma_val, pass_idx + 1, None, None, **d_kw)).result() if (pass_idx < 2 and total_ops < max_ops and ai_mode != 2) else []
            gc.collect()

    c_summary = f" | AI-критик: ok={ai_stats['accept']}, retry={ai_stats['retry']}, rollback={ai_stats['rollback']}" if bool(task_data.get("ai_critic_enabled", True)) else ""
    emit(f"6/6 Сохранение{c_summary}", 95)
    if save_logs:
        w_logs.append(f"DONE: cleaned={total_cleaned}, passes={passes_done}, ops={total_ops}/{max_ops}{c_summary}")
        save_worker_log(w_logs, output_dir, input_path.stem)
    if writer:
        for _ in range(15): write_frame(working_img)
        writer.release()

    cv2.imwrite(str(output_dir / input_path.name), working_img, [cv2.IMWRITE_JPEG_QUALITY, 98])
    del img, working_img, device_mask, shadow_mask, open_bg_mask
    gc.collect()
    return {"file": input_path.name, "status": "ok", "spots_removed": f"{total_cleaned} пятен (проходов: {passes_done}{c_summary})", "video": record_video}
