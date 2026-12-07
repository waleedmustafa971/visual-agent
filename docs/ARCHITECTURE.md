# Architecture

## Data flow (per frame, `main.py`)
1. `camera.Camera.read()` ? mirrored webcam frame (640x480 default).
2. Frame is downscaled to an adaptive-width copy (416-640px) for detection only;
   all landmarks/boxes are normalised, so the HUD still draws on the full frame.
3. `face_gate.FaceDetector` (Tasks BlazeFace, legacy fallback) runs **every 3rd frame**;
   boxes are cached between runs. `face_gate.FaceGate` decides stability:
   exactly one face, area >= `min_face_area_ratio`, centred, stable for `stable_seconds`,
   with a 1.5s flicker grace (actions stop instantly on loss, but the stability
   clock survives brief dropouts).
4. `hand_tracker.HandTracker` (Tasks HandLandmarker, legacy fallback) returns 21 landmarks.
   A <0.3s landmark dropout keeps the last gesture instead of flickering to NONE.
5. `gestures.classify_hand()` -> raw gesture; `smoothing.GestureDebouncer` (5 frames) -> stable
   gesture. `gestures.HoldDetector` handles palm/fist holds (fire once per hold, re-arm after
   a sustained 0.6s release). `gestures.SwipeDetector` watches raw open-palm centre motion.
6. `state_machine.VisualAgentStateMachine`: IDLE -> FACE_GATED -> CONTROL_ACTIVE, PAUSED on
   face loss (auto-resume to CONTROL_ACTIVE if the face returns within 5s), ERROR.
   **Actions only ever fire in CONTROL_ACTIVE and never in practice mode.**
6b. `ar_panel.ARPanel.update()` gets the index fingertip + raw gesture. While it *captures* the hand
   (menu/tool open, or the finger resting on TOOLS) the desktop action step below is skipped.
7. `actions.ActionExecutor` performs the OS action (see platform notes) with per-action
   cooldowns. Everything else is display: `ui.draw_hud()` + optional practice/target overlays.

## Modules
| File | Responsibility |
|---|---|
| `visual_agent/camera.py` | Webcam open/read/release, graceful errors |
| `visual_agent/face_gate.py` | Face detection (Tasks/legacy) + presence gate (NOT identity) |
| `visual_agent/hand_tracker.py` | Hand landmarks (Tasks/legacy), cv2 landmark drawing |
| `visual_agent/gestures.py` | Classification, finger states, pinch ratio, hold/swipe detectors, scroll maths |
| `visual_agent/smoothing.py` | EMA point smoothing, gesture debounce |
| `visual_agent/state_machine.py` | Control states and transitions |
| `visual_agent/actions.py` | Scroll/click/keys/mouse-move; whitelisted keys only |
| `visual_agent/calibration.py` | Practice-mode sample collection -> threshold recommendations |
| `visual_agent/target_window.py` | Focused vs hovered window titles (Windows ctypes) |
| `visual_agent/airmouse.py` | Fingertip -> screen mapping with dead-zone |
| `visual_agent/apps.py` | Window helpers: find an app's windows, preview-visibility check |
| `visual_agent/ar_app.py` | Windows apps in AR: launch/find, live capture, real window kept exactly behind the camera-view panel, click-through topmost preview |
| `visual_agent/ar_panel.py` | AR control panel in the preview: dwell-touch launcher, Tools menu, drawing sheet tool |
| `visual_agent/config.py` | YAML load/save with defaults; `MUSE_API_KEY` env-only accessor |
| `visual_agent/logging_utils.py` | Logging with secret redaction |
| `visual_agent/ui.py` | HUD rendering |
| `visual_agent/settings_ui.py` | Tk settings (key `o` in the agent, or standalone) |
| `visual_agent/tray.py` | Optional pystray tray; IPC via `.agent_pause` / `.agent_quit` files |
| `download_models.py` | One-time Tasks model download (~8 MB) |
| `demo_scroll.py` | Standalone scrollable test window (safe gesture target) |

## Platform notes (Windows scrolling/keys)
- PyAutoGUI 0.9.54's Windows `_scroll` passes `clicks` as the wheel delta instead of
  `clicks * 120`, so apps ignore it. `actions.py` therefore sends wheel events via
  `ctypes` `mouse_event` (120/notch) and navigation/volume keys via `keybd_event`
  virtual-key codes on Windows; PyAutoGUI is used elsewhere and for click/move/failsafe.
- **Wheel events go to the window under the mouse cursor; key events go to the focused
  window.** The HUD shows both targets for exactly this reason.

## Safety model
- Face-presence gating only ? no identity recognition, nothing stored or uploaded.
- Whitelisted actions only: scroll, click (opt-in), PageUp/Down, Home/End, volume,
  browser back/forward, app launcher (opt-in, off by default). No typing, shell, or file ops.
- PyAutoGUI FAILSAFE (mouse to top-left) pauses; fist-hold pauses; `p` pauses;
  face loss pauses instantly.
