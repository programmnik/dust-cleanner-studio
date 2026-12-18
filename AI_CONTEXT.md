# AI CONTEXT: Полный технический контракт DustCleaner Studio

## 1. Обязательные правила разработки
1. **Модульность:** каждый Python-файл в `src/` должен быть **строго до 100 строк**. Любое расширение логики оформляется выносом в отдельный подмодуль.
2. **Атомарность команд:** выдавать **строго 1 файл на 1 блок `cat << 'EOF' > путь`**, не объединяя большие файлы в один скрипт.
3. **Ветка разработки:** вся работа ведётся в ветке `main`.
4. **Чистый UI без смайликов:** в интерфейсе и строках локализации запрещены Unicode-эмодзи — используются только векторные SVG-иконки (`src/qml/icons/*.svg`).
5. **Изоляция данных:** папка `env/` (`config.json`, `.env`) и тестовые изображения `img/` исключены из Git через `.gitignore`.

## 2. Полная карта файлов клиента (`src/`)
- `src/main.py` — точка входа `QGuiApplication` + `QQmlApplicationEngine` (`QT_QUICK_CONTROLS_STYLE=Material`), регистрация `backend` (`AppBridge`).
- `src/config_store.py` — загрузка, сохранение и сброс `DEFAULT_CONFIG` в `env/config.json`.
- `src/resources.py` — чтение `/proc/meminfo` (`MemAvailable`), расчёт числа воркеров от 50% доступной ОЗУ.
- `src/worker.py` — `BatchWorker(QThread)` с `ProcessPoolExecutor(mp_context=spawn, max_tasks_per_child=1)`, `Manager().Queue()` для живых поэтапных логов с точным общим процентом прогресса и принудительной остановкой через `SIGKILL`.
- `src/i18n/` — `ru.json`, `en.json`, `loader.py` (словари локализации QML).
- `src/qml/` — `Main.qml`, `WorkView.qml`, `EditorView.qml`, `SettingsView.qml`, подпапки `components/` (`qmldir`, `TwTokens.qml`, `TwCard.qml`, `TwSettingRow.qml`, `AiSettingsCards.qml`, `WorkerSettingsCards.qml`) и `icons/` (`play.svg`, `stop.svg`, `power.svg`, `folder.svg`, `save.svg`, `reset.svg`).
- `src/ui/qml_bridge.py` & `qml_editor_bridge.py` — Python-бэкенд для QML (`AppBridge` и `QmlEditorController`), проверка существования файлов перед запуском пакета.
- `src/ui/lan_client.py` — HTTP-клиент для `GET /health` и `POST /shutdown` ПК-сервера.
- `src/processor/pipeline.py` — 6-этапный конвейер одного кадра с отправкой прогресса в `_log_q`, гибридным планированием (классика + AI) и овальными масками для целей AI.
- `src/processor/ai_advisor.py` — HTTP-клиент для `POST /ai_detect` (с предварительным ресайзом до `2048 px` и обратным масштабированием координат) и `POST /ai_review`.
- `src/processor/debug_io.py` — экспорт диагностических превью `*_mask_preview.jpg` и текстовых отчётов `*_debug.txt`, `*_worker_log.txt`.
- `src/processor/corners.py` — сглаживание треугольных виньеток по 4 углам кадра.
- `src/processor/zones/` — `cloud_ai.py` (`POST /segment` на LAN GPU-сервер), `local_ai.py` (офлайн-резерв `u2netp`), `mask_ops.py` (порог альфы от `bg_confidence`, заливка внутренних дырок `floodFill`, расширение `padding`).
- `src/processor/detector/` — `common.py` (локальный перепад в `LAB` без искажения гистограммы), `shadow_detector.py` (локальные переходы в тени с разделением на цветные `color_sh` и серые `gray_sh` при отступе `>= 22 px` от кромки), `blob_detector.py` (поиск широких пятен на масштабе `0.25x`), `filters.py` (`fill_donut_holes` + проверка наклонной плоскостью `LAB` по кольцу), `geometry.py` (`minAreaRect`, угол захода, радиус кисти), `planner.py` (классификация `defect_type` и сборка `TaskInstruction`).
- `src/processor/healer.py`, `near_healer.py`, `far_healer.py` — диспетчер ретуши с барьером некасания пера (`dist_to_dev > 18 px`), сохранением яркости тени `L` при удалении цвета в тени, квадратичной поверхностью для открытого фона, проверкой шва и откатом по JSON-вердикту AI-критика.

## 3. JSON-протоколы взаимодействия с ПК-сервером (`dustcleaner-ai-server`)
- **`POST /segment`**: вход `multipart/form-data` (`image`), выход `image/png` (альфа-маска).
- **`POST /ai_detect`**: вход `image`, `mask`, `sensitivity`, `min_area`; выход `{"status": "ok", "defects": [{"cx", "cy", "bbox", "radius", "defect_type", "near_device", "recommended_method", "donor_r", "blend"}]}`.
- **`POST /ai_review`**: вход `before`, `after`, `mask`, `seam_lim`, `res_lim`; выход `{"action": "accept" | "retry" | "rollback", "reason": "...", "method": int, "donor_r": int}`.
- **`POST /shutdown`**: завершение процесса сервера и освобождение GPU VRAM.
