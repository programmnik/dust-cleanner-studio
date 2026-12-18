# DustCleaner Studio

Десктопный комплекс предметной ретуши на **Python 3.12 + PySide6 + OpenCV** с выносом нейросетевой сегментации (`BiRefNet-general`) на отдельный **LAN GPU-сервер** и встроенным интерактивным редактором ручной доводки.

## Документация проекта
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — клиент-серверная схема, контроль ОЗУ, изоляция процессов и конвейер обработки.
- **[docs/ALGORITHMS_DETECTOR.md](docs/ALGORITHMS_DETECTOR.md)** — 4 контура детектора в `LAB`, локальный анализ тени, детектор широких пятен (`0.25x`), топология бубликов и фильтр наклонной плоскости.
- **[docs/ALGORITHMS_HEALERS.md](docs/ALGORITHMS_HEALERS.md)** — раздельные воркеры для зоны тени (`near_healer.py`) и открытого фона (`far_healer.py`), защита от затекания цвета мыши и самопроверка.
- **[docs/UI_AND_CONFIG.md](docs/UI_AND_CONFIG.md)** — справочник настроек (`env/config.json`), иерархическое дерево параметров и работа с ручным редактором.
- **[AI_CONTEXT.md](AI_CONTEXT.md)** — полный технический контракт, карта модулей и правила для AI-ассистентов.

## Быстрый старт
```bash
source .venv/bin/activate
pip install PySide6 opencv-python numpy rembg onnxruntime
python src/main.py
```
