# Changelog

## v0.3.0 (2026-12-04) - Stability, practical air mouse, drawing
- **Camera no longer "disconnects"**: capture moved to a background thread that always keeps
  the newest frame (processing no longer waits on the camera: ~13 -> ~30 FPS on this laptop),
  prefers DirectShow on Windows, and **auto-reconnects** on failed reads / stalls / hung drivers.
  Previously one failed read ended the program. The HUD shows "CAMERA RECONNECTING" meanwhile.
- **Face gate stops cutting control**: 2 s grace for brief dropouts (it used to pause on a single
  missed detection and then wait 0.9 s to re-stabilise), control is kept while your hand covers
  your face (`hand_keepalive_seconds`), small background faces / false positives are ignored
  (`secondary_face_ratio`), a palm misdetected as a second face is dropped, and the area minimum was lowered (0.075 -> 0.03) since the short-range
  model's boxes are tight. Auto-resume window 5 s -> 30 s. `f` toggles the gate live.
- **Gesture accuracy**: pinch and finger states use MediaPipe *world* (metric 3D) landmarks, so a
  finger pointed at the camera is no longer misread as a pinch (the cause of random clicks); a fist
  is no longer read as a pinch; tracking thresholds 0.6 -> 0.5 so fast-moving hands are kept;
  gesture debounce 5 -> 3 frames; 150 ms hand-loss grace.
- **Air mouse rewritten** (`airmouse.AirMouseController` + `mouse_driver.MouseDriver`): palm-centre
  anchor (does not move when you pinch), One Euro filter, active box mapped to the full screen,
  125 Hz output thread that glides between camera frames, SendInput on Windows.
  Pinch = button down/up -> click, double-click and **drag**; thumb+middle = right click;
  V = scroll; fist = hold. Yields to the physical mouse; button always released on hand loss/pause.
- **Draw mode (`b`)** for Paint: index fingertip steers, index-only = pen down, other poses = pen up.
- Windows: opts out of background power throttling (EcoQoS) + above-normal priority, so the
  hand model stays fast while Paint/another app has focus (measured ~55 ms -> ~36 ms on i5-1235U).
- Palm toggle requires a *still* hand (and 2 s while the air mouse is on).
- Settings window: face-gate toggle, hand keepalive, air-mouse area / steadiness / responsiveness, draw mode.
- Pinch threshold reset to 0.30 (new 3D scale; the old 2D 0.41 matched normal pointing).
- 48 unit tests (camera reconnect with a fake capture, mouse driver with a fake backend,
  air-mouse click/drag/scroll/draw, One Euro, pinch hysteresis, face-gate keepalive).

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
