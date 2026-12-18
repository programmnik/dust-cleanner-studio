import json
from pathlib import Path

CONFIG_FILE = Path(__file__).resolve().parents[1] / "env" / "config.json"

DEFAULT_CONFIG = {
    "seg_mode": 0,
    "lan_server_url": "http://192.168.100.58:8199",
    "bg_confidence": 96,
    "padding": 6,
    "gamma": 0.40,
    "adaptive": True,
    "workers": 2,
    "dust_sens": 55,
    "dust_min_area": 6,
    "color_sens": 68,
    "broad_scale_px": 121,
    "broad_max_area": 160000,
    "shadow_width_px": 150,
    "shadow_sens": 65,
    "max_shadow_spot": 3500,
    "plane_z_min": 145,
    "near_method": 1,
    "near_donor_r": 7,
    "near_halo_px": 2,
    "near_feather": 5,
    "near_blend": 95,
    "far_method": 2,
    "far_donor_r": 22,
    "far_halo_px": 6,
    "far_feather": 15,
    "far_blend": 95,
}

def load_app_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_FILE.is_file():
        try:
            saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception:
            pass
    return cfg

def save_app_config(cfg: dict):
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    merged = dict(DEFAULT_CONFIG)
    merged.update(cfg)
    CONFIG_FILE.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
