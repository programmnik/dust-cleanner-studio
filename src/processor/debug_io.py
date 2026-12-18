import cv2
from pathlib import Path
from .zones import render_mask_preview

def save_mask_debug_report(img, device_mask, plan, dbg: dict, output_dir: Path, stem: str):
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

def save_worker_log(w_logs: list[str], output_dir: Path, stem: str):
    (output_dir / f"{stem}_worker_log.txt").write_text("\n".join(w_logs), encoding="utf-8")
