import json
from pathlib import Path
import urllib.request

ENV_FILE = Path(__file__).resolve().parents[2] / "env" / ".env"

def read_lan_url() -> str:
    if ENV_FILE.is_file():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("LAN_SERVER_URL="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""

def write_lan_url(url: str):
    ENV_FILE.parent.mkdir(parents=True, exist_ok=True)
    ENV_FILE.write_text(f"# Адрес AI-сервера на ПК\nLAN_SERVER_URL={url}\n", encoding="utf-8")

def normalize_url(raw: str) -> str:
    u = raw.strip().rstrip("/")
    if u and not u.startswith("http"):
        u = f"http://{u}"
    return u

def ping_server(raw_url: str) -> tuple[bool, str]:
    base = normalize_url(raw_url)
    if not base:
        return False, "Укажите адрес сервера (например, http://192.168.1.50:8199)"
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=4) as resp:
            info = json.loads(resp.read().decode("utf-8"))
            provs = ", ".join(info.get("providers", []))
            return True, f"✔ Сервер активен: {info.get('model')} ({provs})"
    except Exception as e:
        return False, f"✖ Сервер недоступен ({base}): {e}"

def shutdown_server(raw_url: str) -> tuple[bool, str]:
    base = normalize_url(raw_url)
    if not base:
        return False, "Адрес сервера не указан"
    try:
        req = urllib.request.Request(f"{base}/shutdown", data=b"{}", method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return True, data.get("msg", "Сервер остановлен")
    except Exception as e:
        return False, f"Сервер уже выключен или недоступен: {e}"
