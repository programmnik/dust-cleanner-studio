import json
from pathlib import Path

I18N_DIR = Path(__file__).resolve().parent

def load_translations(lang: str = "ru") -> dict[str, str]:
    target = I18N_DIR / f"{lang}.json"
    if not target.is_file():
        target = I18N_DIR / "ru.json"
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}
