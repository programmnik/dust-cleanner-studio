import cv2
import numpy as np
import math
import random
from pathlib import Path


def adjust_gamma(image: np.ndarray, gamma: float = 0.40) -> np.ndarray:
    """Имитация выкручивания гаммы для проявления пыли."""
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)


def create_background_mask(img: np.ndarray, padding: int = 35) -> np.ndarray:
    """
    Выделяет ТОЛЬКО чистый нейтральный фон вокруг объекта (255 = фон, 0 = объект/тень).
    Использует цветовое пространство LAB (отделяет бежевый корпус и черный кабель)
    и заливку от краев кадра (floodFill), чтобы гарантированно не зайти внутрь предмета.
    """
    h, w = img.shape[:2]
    blurred = cv2.GaussianBlur(img, (15, 15), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    # Берем образцы цвета фона по 4 углам (отступ 15px от края)
    corners_coords = [(15, 15), (15, w - 15), (h - 15, 15), (h - 15, w - 15)]
    bg_a = np.median([A[y, x] for y, x in corners_coords])
    bg_b = np.median([B[y, x] for y, x in corners_coords])

    # Цветовое отклонение от нейтрального фона (отсекает бежевый корпус и желтые кнопки)
    color_diff = np.hypot(A.astype(np.float32) - bg_a, B.astype(np.float32) - bg_b)

    # Кандидаты в фон: нейтральные по цвету и достаточно светлые (отсекает черный провод и глубокую тень)
    is_neutral = color_diff < 5.5
    is_bright = L > 115
    raw_bg = np.where(is_neutral & is_bright, 255, 0).astype(np.uint8)

    # Заливка (FloodFill) от всех 4 углов кадра — оставляем только внешний связный фон,
    # полностью исключая любые светлые блики внутри самого объекта
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    bg_connected = np.zeros((h, w), np.uint8)

    for cy, cx in corners_coords:
        if raw_bg[cy, cx] == 255 and bg_connected[cy, cx] == 0:
            temp = raw_bg.copy()
            cv2.floodFill(temp, ff_mask, (cx, cy), 128)
            bg_connected[temp == 128] = 255

    # Убираем мелкие дырки на фоне (от самих соринок), чтобы соринки попали ВНУТРЬ разрешенной зоны
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    bg_filled = cv2.morphologyEx(bg_connected, cv2.MORPH_CLOSE, close_kernel)

    # Сужаем границу фона (erode) на величину padding, чтобы создать безопасный буфер
    # вокруг мыши, провода и мягкой тени
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (padding, padding))
    safe_bg_mask = cv2.erode(bg_filled, erode_kernel, iterations=1)

    return safe_bg_mask


def find_dust_spots(img: np.ndarray, safe_bg_mask: np.ndarray, gamma: float = 0.40) -> list:
    """Ищет координаты и радиусы соринок строго внутри safe_bg_mask."""
    gamma_img = adjust_gamma(img, gamma)
    gray = cv2.cvtColor(gamma_img, cv2.COLOR_BGR2GRAY)

    # Black-Hat и Top-Hat выявляют мелкие темные и светлые соринки на градиентном фоне
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    combined = cv2.add(blackhat, tophat)

    # Строго обнуляем всё, что находится вне чистого белого фона
    combined[safe_bg_mask == 0] = 0

    # Чувствительный порог (10), чтобы ловить мелкую пыль на белом фоне
    _, thresh = cv2.threshold(combined, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    spots = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Отсекаем одиночный шум матрицы (< 2px) и крупные артефакты (> 500px)
        if 2 <= area <= 500:
            (x, y), radius = cv2.minEnclosingCircle(cnt)
            # Дополнительная проверка, что центр соринки точно в разрешенной зоне
            if safe_bg_mask[int(y), int(x)] > 0:
                spots.append((int(x), int(y), max(int(radius) + 5, 9)))

    if not spots:
        return []

    # Сортируем соринки методом ближайшего соседа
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
    """Отрисовывает аккуратный курсор лечебной кисти."""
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
    padding_val = task_data["padding"]

    img = cv2.imread(str(input_path))
    if img is None:
        return {"file": input_path.name, "status": "error", "msg": "Не удалось открыть файл"}

    h, w = img.shape[:2]
    safe_bg_mask = create_background_mask(img, padding=padding_val)
    spots = find_dust_spots(img, safe_bg_mask, gamma=gamma_val)

    working_img = img.copy()
    video_writer = None

    scale = min(1.0, 1920.0 / max(w, h))
    vw, vh = int(w * scale), int(h * scale)

    if record_video:
        video_path = output_dir / f"{input_path.stem}_report.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (vw, vh))

        # 1. Плавное "выкручивание" гаммы до 0.40
        for step in range(15):
            cur_gamma = 1.0 - (1.0 - gamma_val) * (step / 14.0)
            frame = adjust_gamma(working_img, cur_gamma)
            frame_resized = cv2.resize(frame, (vw, vh))
            cv2.putText(frame_resized, f"Gamma: {cur_gamma:.2f}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            video_writer.write(frame_resized)

    curr_x, curr_y = w // 2, h // 2

    # 2. Обработка каждой соринки на белом фоне
    for idx, (sx, sy, radius) in enumerate(spots):
        if record_video:
            dist = math.hypot(sx - curr_x, sy - curr_y)
            flight_frames = max(3, min(12, int(dist / 80)))
            ctrl_x = (curr_x + sx) // 2 + random.randint(-40, 40)
            ctrl_y = (curr_y + sy) // 2 + random.randint(-40, 40)

            for f in range(1, flight_frames + 1):
                t = f / flight_frames
                bx = int((1 - t)**2 * curr_x + 2 * (1 - t) * t * ctrl_x + t**2 * sx)
                by = int((1 - t)**2 * curr_y + 2 * (1 - t) * t * ctrl_y + t**2 * sy)

                vis_frame = adjust_gamma(working_img, gamma_val)
                vis_resized = cv2.resize(vis_frame, (vw, vh))
                draw_brush_cursor(vis_resized, int(bx * scale), int(by * scale), int(radius * scale), active=False)
                video_writer.write(vis_resized)

        spot_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(spot_mask, (sx, sy), radius, 255, -1)
        # Страховка: обрезаем круг кисти строго по границе чистого фона
        spot_mask[safe_bg_mask == 0] = 0

        healed_patch = cv2.inpaint(working_img, spot_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

        passes = 3
        for p in range(1, passes + 1):
            alpha = p / passes
            angle = p * (2 * math.pi / passes)
            offset_x = int(math.cos(angle) * (radius * 0.35))
            offset_y = int(math.sin(angle) * (radius * 0.35))

            working_img = cv2.addWeighted(healed_patch, alpha, working_img, 1.0 - alpha, 0)

            if record_video:
                for _ in range(2):
                    vis_frame = adjust_gamma(working_img, gamma_val)
                    vis_resized = cv2.resize(vis_frame, (vw, vh))
                    draw_brush_cursor(
                        vis_resized,
                        int((sx + offset_x) * scale),
                        int((sy + offset_y) * scale),
                        int(radius * scale),
                        active=True
                    )
                    video_writer.write(vis_resized)

        curr_x, curr_y = sx, sy

    # 3. Возврат нормальной гаммы
    if record_video:
        for step in range(15):
            cur_gamma = gamma_val + (1.0 - gamma_val) * (step / 14.0)
            frame = adjust_gamma(working_img, cur_gamma)
            frame_resized = cv2.resize(frame, (vw, vh))
            video_writer.write(frame_resized)

        final_resized = cv2.resize(working_img, (vw, vh))
        for _ in range(30):
            video_writer.write(final_resized)
        video_writer.release()

    out_img_path = output_dir / input_path.name
    cv2.imwrite(str(out_img_path), working_img, [cv2.IMWRITE_JPEG_QUALITY, 98])

    return {
        "file": input_path.name,
        "status": "ok",
        "spots_removed": len(spots),
        "video": record_video
    }
