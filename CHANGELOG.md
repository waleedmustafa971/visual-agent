# Changelog

## v0.2.0 (2026-11-30) ? Stability, Tasks API, air mouse, settings
- Migrated face/hand detection to the MediaPipe **Tasks API** (HandLandmarker + BlazeFace,
  models in `models/` via `download_models.py`) with automatic fallback to legacy solutions.
- Practice/calibration mode (`c`): live face-area / pinch-ratio readouts, palm-hold progress,
  Enter saves user-measured thresholds to `config.yaml` (applied live).
- Target-window HUD: shows `Keys -> focused window` and `Scroll -> window under mouse`.
- Air-mouse mode (`m`): index fingertip moves the cursor (EMA smoothing, margin mapping, dead-zone).
- Settings UI (`visual_agent/settings_ui.py`, key `o`) and optional system tray
  (`visual_agent/tray.py`, single-instance, communicates via `.agent_pause` / `.agent_quit` flags).
- Stability fixes from live telemetry:
  - Face gate: full-range model, low-score filtering, 1.5s flicker grace, control auto-resumes
    if the face returns within 5s.
  - Palm/fist holds fire once per hold and re-arm only after a sustained 0.6s release
    (a 1-frame gesture flicker can no longer toggle control mid-use).
  - Windows scrolling: PyAutoGUI 0.9.54 sends sub-notch wheel deltas that apps ignore;
    `actions.py` now sends a real 120-per-notch delta via ctypes on Windows.
  - Pinch is scale-invariant (distance / hand size), threshold 0.22, needs a sustained
    0.6s release to re-arm, 1.5s click cooldown (prevents false clicks while pointing).
  - Face detection runs every 3rd frame; detection runs on a 512-640px-wide copy of the
    frame with adaptive width (drops to 416px if FPS < 18). Typical result: 20-30 FPS.
- New gestures: three-finger fast scroll, palm swipes (PageUp/Down, browser back/forward),
  thumb up/down volume, pinch click.
- 31 unit tests, all passing, no camera/display/API key required.

## v0.1.0 (2026-11-30) ? Initial build
- Webcam capture (mirrored, q/Esc/d/p keys), face-presence gating, MediaPipe Hands gestures,
  state machine (IDLE/FACE_GATED/CONTROL_ACTIVE/PAUSED/ERROR), PyAutoGUI scroll, HUD,
  config.yaml, secret-safe logging (MUSE_API_KEY is env-only and redacted).
