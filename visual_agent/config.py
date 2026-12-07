"""Config loading. Never logs secrets; MUSE_API_KEY is env-only, optional."""
from __future__ import annotations
import copy, os
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "camera": {"index": 0, "width": 640, "height": 480, "mirror": True, "backend": "auto", "fps": 30,
               "mjpg": False, "exposure": None},
    "face_gate": {"enabled": True, "min_face_area_ratio": 0.03, "center_tolerance": 0.7, "stable_seconds": 0.6,
                  "grace_seconds": 2.0, "hand_keepalive_seconds": 20.0, "secondary_face_ratio": 0.35},
    "hand": {"max_hands": 1, "min_detection_confidence": 0.5, "min_tracking_confidence": 0.5,
             "min_presence_confidence": 0.5},
    "gestures": {"open_palm_hold_seconds": 1.0, "fist_hold_seconds": 1.2, "pinch_threshold": 0.28,
                "gesture_stable_frames": 3, "cooldown_ms": 300, "enable_fist_emergency": True,
                "palm_hold_max_speed": 0.25, "toggle_gesture": "rock"},
    "scroll": {"scroll_up_speed": 12, "scroll_down_speed": 12, "dead_zone": 0.02, "scroll_dead_zone": 0.02,
               "max_units_per_frame": 40, "scroll_cooldown_ms": 50, "cooldown_ms": 50, "smoothing_alpha": 0.35},
    "actions": {"enable_scroll": True, "enable_click": False, "enable_app_launcher": False,
                "enable_page_keys": True, "enable_volume": True},
    "air_mouse": {"enabled": False, "mode": "mouse", "region_width": 0.42, "region_height": 0.36,
                  "region_center_x": 0.5, "region_center_y": 0.5, "smoothing": 1.2, "responsiveness": 0.02, "speed_cutoff": 2.0,
                  "click_freeze_ms": 150, "drag_start_px": 20, "pinch_release_factor": 1.3, "scroll_step": 0.035, "scroll_invert": False,
                  "driver_rate_hz": 125, "follow": 0.6, "palm_toggle_seconds": 2.0,
                  "motion": "relative", "trackpad_slow_gain": 0.4, "trackpad_fast_gain": 2.2,
                  "trackpad_accel_low": 300, "trackpad_accel_high": 2500, "trackpad_rest_speed": 40,
                  "adaptive_pinch": True, "prediction_ms": 30, "auto_draw": True, "draw_pen": "pinch",
                  "auto_draw_processes": ["mspaint.exe", "paintdotnet.exe", "krita.exe", "mypaint.exe",
                                          "ms-whiteboard-cmd.exe", "whiteboard.exe"],
                  "auto_draw_titles": ["excalidraw", "tldraw", "whiteboard"]},
    "ui": {"status_overlay": True},
    "ar_panel": {"enabled": True, "dwell_seconds": 0.6, "pen": "pinch", "tools": ["windows", "paint", "sheet"],
                 "app_scale": 1.85, "app_dwell_seconds": 0.7, "sheet_opacity": 0.82, "save_dir": "drawings"},
    "state": {"resume_window_seconds": 30.0},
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
