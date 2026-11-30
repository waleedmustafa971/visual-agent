"""Config loading. Never logs secrets; MUSE_API_KEY is env-only, optional."""
from __future__ import annotations
import copy, os
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "camera": {"index": 0, "width": 1280, "height": 720, "mirror": True},
    "face_gate": {"enabled": True, "min_face_area_ratio": 0.08, "center_tolerance": 0.35, "stable_seconds": 0.5},
    "hand": {"max_hands": 1, "min_detection_confidence": 0.6, "min_tracking_confidence": 0.6},
    "gestures": {"open_palm_hold_seconds": 1.0, "fist_hold_seconds": 1.0, "pinch_threshold": 0.04,
                "gesture_stable_frames": 5, "cooldown_ms": 300, "enable_fist_emergency": True},
    "scroll": {"scroll_up_speed": 12, "scroll_down_speed": 12, "dead_zone": 0.02, "scroll_dead_zone": 0.02,
               "max_units_per_frame": 40, "scroll_cooldown_ms": 50, "cooldown_ms": 50, "smoothing_alpha": 0.35},
    "actions": {"enable_scroll": True, "enable_click": False, "enable_app_launcher": False},
    "safety": {"failsafe": True, "pause_hotkey": "ctrl+alt+esc"},
    "logging": {"level": "INFO", "log_file": "visual_agent.log"},
}

def _merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out

def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return copy.deepcopy(DEFAULT_CONFIG)
    try:
        import yaml  # PyYAML
    except ImportError:
        return copy.deepcopy(DEFAULT_CONFIG)
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return _merge(DEFAULT_CONFIG, data)

def get_muse_api_key() -> str | None:
    """Optional Muse integration only. Value is never logged or stored."""
    return os.environ.get("MUSE_API_KEY") or None


def save_config(cfg: dict, path: str | Path = "config.yaml") -> None:
    import yaml
    with Path(path).open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
