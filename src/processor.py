import cv2
import numpy as np
import math
import random
from pathlib import Path


def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)


def create_masks(img: np.ndarray, device_padding: int = 10) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    blurred = cv2.GaussianBlur(img, (11, 11), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    corners_coords = [(15, 15), (15, w - 15), (h - 15, 15), (h - 15, w - 15)]
    bg_a = np.median([A[y, x] for y, x in corners_coords])
    bg_b = np.median([B[y, x] for y, x in corners_coords])

    color_diff = np.hypot(A.astype(np.float32) - bg_a, B.astype(np.float32) - bg_b)
    is_device_raw = np.where((color_diff > 4.2) | (L < 65), 255, 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(is_device_raw, connectivity=8)
    device_mask = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 1500:
            device_mask[labels == i] = 255

    contours, _ = cv2.findContours(device_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(device_mask, contours, -1, 255, thickness=cv2.FILLED)

    pad_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (device_padding * 2 + 1, device_padding * 2 + 1))
    protected_device = cv2.dilate(device_mask, pad_kernel, iterations=1)
    safe_work_mask = cv2.bitwise_not(protected_device)

    shadow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (151, 151))
    near_device = cv2.dilate(protected_device, shadow_kernel, iterations=1)
    shadow_zone_mask = cv2.bitwise_and(near_device, safe_work_mask)

    return safe_work_mask, shadow_zone_mask


def find_dust_and_spots(
    img: np.ndarray,
    safe_work_mask: np.ndarray,
    shadow_zone_mask: np.ndarray,
    gamma: float = 0.40,
    sensitivity_thresh: int = 8
) -> list:
    gamma_img = adjust_gamma(img, gamma)
    gray = cv2.cvtColor(gamma_img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    wide_bg = cv2.GaussianBlur(gray, (65, 65), 0)
    wide_diff = np.abs(gray - wide_bg)

    gray_u8 = gray.astype(np.uint8)
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    morph_detail = cv2.add(
        cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, small_kernel),
        cv2.morphologyEx(gray_u8, cv2.MORPH_TOPHAT, small_kernel)
    ).astype(np.float32)

    combined = np.maximum(wide_diff * 1.3, morph_detail)
    combined[safe_work_mask == 0] = 0

    _, thresh = cv2.threshold(combined.astype(np.uint8), sensitivity_thresh, 255, cv2.THRESH_BINARY)
    merge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, merge_kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 3:
            continue

        (x, y), radius = cv2.minEnclosingCircle(cnt)
        ix, iy = int(x), int(y)

        if ix < 0 or iy < 0 or ix >= safe_work_mask.shape[1] or iy >= safe_work_mask.shape[0]:
            continue
        if safe_work_mask[iy, ix] == 0:
            continue

        in_shadow = shadow_zone_mask[iy, ix] > 0
        max_allowed_area = 180 if in_shadow else 3500

        if area <= max_allowed_area:
            brush_radius = max(int(radius) + 6, 10)
            score = float(combined[iy, ix]) * math.sqrt(area)
            candidates.append((score, ix, iy, brush_radius))

    if not candidates:
        return []

    candidates.sort(key=lambda item: item[0], reverse=True)
    spots = [(x, y, r) for _, x, y, r in candidates[:45]]

    ordered = [spots.pop(0)]
    while spots:
        last_x, last_y, _ = ordered[-1]
        nearest_idx = min(
            range(len(spots)),
            key=lambda i: (spots[i][0] - last_x) ** 2 + (spots[i][1] - last_y) ** 2
        )
        ordered.append(spots.pop(nearest_idx))

    return ordered


def draw_brush_cursor(frame: np.ndarray, x: int, y: int, radius: int, active: bool = False):
    color = (0, 220, 120) if active else (255, 255, 255)
    cv2.circle(frame, (x, y), radius, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), radius, color, 1, cv2.LINE_AA)
    cv2.line(frame, (x - 4, y), (x + 4, y), color, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y - 4), (x, y + 4), color, 1, cv2.LINE_AA)


def process_single_image(task_data: dict) -> dict:
    input_path = Path(task_data["input_path"])
    output_dir = Path(task_data["output_dir"])
    record_video = task_data["record_video"]
    gamma_val = task_data["gamma"]
    device_padding = min(int(task_data.get("padding", 10)), 14)

    img = cv2.imread(str(input_path))
    if img is None:
        return {"file": input_path.name, "status": "error", "msg": "Не удалось открыть файл"}

    h, w = img.shape[:2]
    safe_work_mask, shadow_zone_mask = create_masks(img, device_padding=device_padding)

    working_img = img.copy()
    scale = min(1.0, 1920.0 / max(w, h))
    vw, vh = int(w * scale), int(h * scale)
    video_writer = None

    def write_frame(frame_img: np.ndarray, label: str = "", cursor: tuple = None):
        if not video_writer:
            return
        vis = cv2.resize(frame_img, (vw, vh))
        if label:
            cv2.putText(vis, label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        if cursor:
            cx, cy, r, active = cursor
            draw_brush_cursor(vis, int(cx * scale), int(cy * scale), int(r * scale), active=active)
        video_writer.write(vis)

    if record_video:
        video_path = output_dir / f"{input_path.stem}_report.mp4"
        video_writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (vw, vh))
        for step in range(15):
            g = 1.0 - (1.0 - gamma_val) * (step / 14.0)
            write_frame(adjust_gamma(working_img, g), f"Gamma: {g:.2f}")

    curr_x, curr_y = w // 2, h // 2
    total_spots, passes_done, max_passes = 0, 0, 5

    for pass_idx in range(1, max_passes + 1):
        spots = find_dust_and_spots(
            working_img, safe_work_mask, shadow_zone_mask,
            gamma=gamma_val, sensitivity_thresh=(8 if pass_idx == 1 else 7)
        )
        if not spots:
            break

        passes_done = pass_idx
        total_spots += len(spots)
        pass_label = f"Check pass: {pass_idx}/{max_passes}"

        for sx, sy, radius in spots:
            if record_video:
                steps = max(2, min(8, int(math.hypot(sx - curr_x, sy - curr_y) / 100)))
                cx = (curr_x + sx) // 2 + random.randint(-30, 30)
                cy = (curr_y + sy) // 2 + random.randint(-30, 30)
                for f in range(1, steps + 1):
                    t = f / steps
                    bx = int((1 - t)**2 * curr_x + 2 * (1 - t) * t * cx + t**2 * sx)
                    by = int((1 - t)**2 * curr_y + 2 * (1 - t) * t * cy + t**2 * sy)
                    write_frame(adjust_gamma(working_img, gamma_val), pass_label, (bx, by, radius, False))

            spot_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(spot_mask, (sx, sy), radius, 255, -1)
            spot_mask[safe_work_mask == 0] = 0

            healed = cv2.inpaint(working_img, spot_mask, min(12, max(5, int(radius * 0.4))), cv2.INPAINT_TELEA)

            for p in range(1, 4):
                working_img = cv2.addWeighted(healed, p / 3.0, working_img, 1.0 - p / 3.0, 0)
                if record_video:
                    angle = p * (2 * math.pi / 3.0)
                    ox = sx + int(math.cos(angle) * radius * 0.35)
                    oy = sy + int(math.sin(angle) * radius * 0.35)
                    for _ in range(2):
                        write_frame(adjust_gamma(working_img, gamma_val), pass_label, (ox, oy, radius, True))

            curr_x, curr_y = sx, sy

    if record_video:
        for step in range(15):
            g = gamma_val + (1.0 - gamma_val) * (step / 14.0)
            write_frame(adjust_gamma(working_img, g))
        for _ in range(30):
            write_frame(working_img)
        video_writer.release()

    cv2.imwrite(str(output_dir / input_path.name), working_img, [cv2.IMWRITE_JPEG_QUALITY, 98])
    return {
        "file": input_path.name,
        "status": "ok",
        "spots_removed": f"{total_spots} (проходов: {passes_done})",
        "video": record_video
    }
