# AI CONTEXT: Технический контракт DustCleaner Studio

## 1. Правила генерации и редактирования кода
1. **Лимит размера файла:** каждый Python-файл в `src/` должен быть **строго до 100 строк**. При добавлении новой логики выносить её в отдельный подмодуль.
2. **Атомарность команд:** выдавать ровно 1 файл на 1 блок `cat << 'EOF' > путь`, не объединяя длинные файлы в один скрипт.
3. **Ветка разработки:** вся работа ведётся исключительно в ветке `main`.
4. **Изоляция данных:** `env/` (`config.json`, `.env`) и `img/` игнорируются в `.gitignore`.

## 2. Полная карта файлов проекта (`src/`)
- `src/main.py` — запуск `QApplication` с тёмной темой `DARK_MODERN_QSS`.
- `src/config_store.py` — загрузка/сохранение/сброс `DEFAULT_CONFIG` в `env/config.json`.
- `src/resources.py` — чтение `/proc/meminfo` (`MemAvailable`), расчёт числа воркеров от 50% доступной ОЗУ.
- `src/worker.py` — `BatchWorker(QThread)` с `ProcessPoolExecutor(mp_context=spawn, max_tasks_per_child=1)` и жёсткой остановкой по `SIGKILL`.
- `src/ui/theme.py` — кастомная тёмная таблица стилей `DARK_MODERN_QSS`.
- `src/ui/main_window.py` — главное окно с 3 вкладками (`WorkTab`, `EditorTab`, `SettingsTab`), фильтрация несуществующих файлов перед запуском.
- `src/ui/work_tab.py` — очередь файлов, папка вывода, галочки диагностики маски, видеоотчётов и сохранения `.txt`-логов, кнопка выключения ПК-сервера.
- `src/ui/settings_tab.py` & `src/ui/settings_pages.py` — иерархическое дерево настроек (`QTreeWidget` + `QStackedWidget`), кнопки сохранения в `env/config.json` и сброса.
- `src/ui/editor_tab.py` & `src/ui/editor_canvas.py` — интерактивный редактор масок (кисть/ластик для пятен и маски мыши) и локальный запуск воркера на один кадр.
- `src/ui/lan_client.py` — HTTP-клиент для `GET /health` и `POST /shutdown` LAN-сервера.
- `src/processor/pipeline.py` — конвейер одного кадра: проверка файла → `segment_three_zones` → `smudge_corner_triangles` → 4 прохода `build_cleaning_plan` + `execute_instruction_with_verify` → экспорт JPEG/MP4/логов.
- `src/processor/debug_io.py` — сохранение превью диагностики `*_mask_preview.jpg` и текстовых логов `*_debug.txt`, `*_worker_log.txt`.
- `src/processor/corners.py` — детекция и сглаживание треугольных виньеток в 4 углах кадра.
- `src/processor/zones/` — `cloud_ai.py` (запрос `POST /segment` на LAN GPU-сервер `2048px`), `local_ai.py` (офлайн-откат `u2netp`), `mask_ops.py` (порог альфы от `bg_confidence`, заливка внутренних полостей `floodFill`, расширение `padding`, построение 3 зон).
- `src/processor/detector/` — `common.py` (нормализация `LAB`, карта мелкой пыли, сортировка от крупного к ближнему), `shadow_detector.py` (локальный градиент в тени с заполнением маски мыши ближайшими краевыми пикселями), `blob_detector.py` (детектор широких пятен на масштабе `0.25x`), `filters.py` (заливка дырок «бублика» + проверка над наклонной плоскостью `LAB` по кольцу), `geometry.py` (`minAreaRect`, угол захода, радиус кисти), `planner.py` (сборка `TaskInstruction`).
- `src/processor/healer.py`, `near_healer.py`, `far_healer.py` — диспетчер зачистки с проверкой в гамма-пространстве (`_verify_cleaned`), изофота тени для `near_device=True` и квадратичная поверхность для `near_device=False`.

## 3. Ключевые контракты данных
- **`task_data: dict`** (передаётся из `MainWindow` в `process_single_image`): содержит все ключи из `DEFAULT_CONFIG` плюс `input_path`, `output_dir`, `record_video`, `mask_preview_only`, `save_debug_logs`.
- **`TaskInstruction`** (`detector/planner.py`): `cx, cy, radius, brush_radius, entry_angle, axis_angle, is_elongated, bbox, local_mask, area, contrast, near_device, max_attempts`.
- **Детальная документация:** см. `docs/ARCHITECTURE.md`, `docs/ALGORITHMS_DETECTOR.md`, `docs/ALGORITHMS_HEALERS.md`, `docs/UI_AND_CONFIG.md`.
