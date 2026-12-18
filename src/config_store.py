import json
from pathlib import Path

CONFIG_FILE = Path(__file__).resolve().parents[1] / "env" / "config.json"

DEFAULT_CONFIG = {
    "ui_theme": "Dark",
    "ui_lang": "ru",
    "seg_mode": 0,
    "lan_server_url": "http://192.168.100.58:8199",
    "bg_confidence": 96,
    "padding": 6,
    "gamma": 0.40,
    "adaptive": True,
    "workers": 2,
    "ai_detect_mode": 1,
    "ai_detect_sens": 65,
    "ai_detect_min_area": 5,
    "ai_critic_enabled": True,
    "ai_critic_scope": 1,
    "ai_critic_seam_limit": 32,
    "ai_critic_residue_limit": 45,
    "dust_sens": 55,
    "dust_min_area": 10,
    "color_sens": 68,
    "broad_scale_px": 121,
    "broad_max_area": 160000,
    "shadow_width_px": 150,
    "shadow_sens": 58,
    "max_shadow_spot": 3500,
    "plane_z_min": 155,
    "near_method": 0,
    "near_donor_r": 7,
    "near_halo_px": 2,
    "near_feather": 5,
    "near_blend": 95,
    "near_keep_luma_color": True,
    "near_seam_rollback": True,
    "near_sub_steps": 8,
    "far_method": 2,
    "far_donor_r": 24,
    "far_halo_px": 6,
    "far_feather": 15,
    "far_blend": 98,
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

def reset_app_config() -> dict:
    if CONFIG_FILE.is_file():
        CONFIG_FILE.unlink()
    return dict(DEFAULT_CONFIG)
