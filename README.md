# Visual Agent (Local, Real-Time)

A local webcam gesture controller: face-presence gating + MediaPipe hand gestures mapped to safe desktop actions (scroll, optional click, optional app launcher). **Runs entirely on-device by default. No camera frames are sent to any cloud service.**

> **Security warning:** Never hardcode API keys. This app works with **no API key**. An optional Muse integration (not included / not required) would read `MUSE_API_KEY` only from the environment. **If a key was ever shared (chat, screenshot, commit), revoke/rotate it immediately.** `.env` is git-ignored; never commit it.

## Documentation
- `docs/ARCHITECTURE.md` ? data flow, modules, safety model, Windows wheel/key notes
- `docs/TROUBLESHOOTING.md` ? every failure hit during development and its fix
- `docs/ROADMAP.md` ? current state and what to build next (start here next session)
- `CHANGELOG.md` ? v0.1 -> v0.2 history

## Quick start on this machine (already set up)
Double-click **`run.bat`** (uses the project venv). To start with Windows: settings window (`o`) >
"Start with Windows", or `python -m visual_agent.startup enable` (disable with `disable`).
```powershell
.\.venv312\Scripts\python.exe main.py          # agent (Tasks API, models in models/)
.\.venv312\Scripts\python.exe demo_scroll.py  # optional safe scroll-test window
```
Fresh machine: create a Python 3.12 venv, `pip install -r requirements.txt`,
`python download_models.py`, then `python main.py`.

## What "reads your face only" means
Face **presence** gating only (exactly one face, large enough, centred, stable). This is **not** biometric identity recognition, and no face data is stored or uploaded. Any future identity gating must be local, opt-in/consent-based, and documented.

## Models (MediaPipe Tasks API)
Run `python download_models.py` once to fetch the local Tasks models (~8 MB, from Google's public bucket) into `models/`. The app prefers the Tasks API (HandLandmarker + BlazeFace) and falls back to the legacy solutions API if models are missing (`VISUAL_AGENT_USE_LEGACY=1` forces legacy).

## Practice / calibration, air mouse, settings, tray
- Press `c` in the preview: **practice mode** (actions off) showing face area vs minimum, pinch ratio vs threshold, palm-hold progress, and sample counts. Press **Enter** in practice mode to save calibrated thresholds to `config.yaml` (applied live).
- HUD also shows **Keys ? focused window** and **Scroll ? window under mouse** (keys and scroll go to different places; a warning appears when the agent window itself is focused).
- Press `m`: **air mouse** (on by default in the shipped config). While `CONTROL_ACTIVE`, your **palm centre** drives the cursor:
  - **Trackpad mode (default)**: the cursor moves by how far your hand moves, with acceleration - slow = precise, quick flick = across the screen. **Fist = lift** (reposition your hand without moving the cursor).
  - Press `t` for **box mode**: the box drawn on the preview maps to the whole screen.
  - **Learned pinch threshold**: while you use it, the app learns where your pinch and open-hand readings sit and keeps the threshold between them (bounded 0.22-0.38, saved to `pinch_profile.json`; HUD shows `pinch x / thr y learned`). Turn off with `air_mouse.adaptive_pinch: false`.
  - **Pinch thumb + index** = left button down; open = up. Quick pinch = click, double pinch = double-click, **pinch and move = drag**.
  - **Pinch thumb + middle** = right click.  **Two fingers up (V)** = scroll by moving the hand up/down.  **Fist** = lift / hold the cursor still.
  - Touch the physical mouse and the air mouse yields for 1 s. Hand lost = button released.
- Press `b`: **Draw mode** for Paint / whiteboards: the cursor follows your **index fingertip**; **index finger only = pen down (draws)**, two fingers / open hand = pen up (move without drawing). Press `b` again for normal mouse mode.
- Press `f`: face gate on/off (live).
- **AR control panel** (key `a` to hide/show): a **TOOLS** button floats in the top right of the camera
  preview. *Touch* it by pointing your index finger at it and holding still ~0.6 s (a ring fills).
  The Tools menu opens. **Open windows** shows a frosted-glass panel with live thumbnails of your open
  windows (like Vision Pro / Quest): point + hold one to take it into AR; it works exactly like Paint below
  and goes back to its original place and size when you close it. **Windows Paint** opens the *real* Paint as a window **inside the camera view**:
  you see the live app with your hand over it, and use it with your hand: **point + hold still = click**
  (a ring fills at the cursor, like the AR buttons; `ar_panel.app_dwell_seconds`), **pinch and move =
  draw / drag**, **two fingers = scroll**. The cursor is your index fingertip. Point + hold **CLOSE** (top right) to leave; closing Paint also ends it. While an app is
  open the camera window is enlarged (`ar_panel.app_scale`), stays on top and lets clicks pass through
  to the real app, which sits exactly behind the panel; the cursor cannot leave the app.
  **Drawing sheet**: a translucent sheet inside the camera view:
  **pinch thumb + index = draw, open the pinch = stop** (point = move without drawing;
  `ar_panel.pen: point` restores index-finger drawing). Toolbar (touch the same way): colours,
  size, eraser, clear (hold longer), **save** (PNG in `drawings/`), close. While the panel is open,
  desktop control (air mouse, scroll, clicks) is paused so you never click what is behind the preview.
- **Status pill**: a small always-on-top, click-through pill at the top of the screen shows ON/OFF, trackpad/draw and button state while you work in other apps (`s` hides it).
- **Auto Draw mode**: focusing Paint (or Paint.NET, Krita, Whiteboard, Excalidraw/tldraw tabs) switches the air mouse to Draw mode and back when you leave (`air_mouse.auto_draw`, `auto_draw_processes`, `auto_draw_titles`). Pressing `b` overrides it until focus changes.
- **Live settings**: edits to `config.yaml` (or Save in the settings window) are applied within ~1 s without restarting (camera / hand-model settings on next start).
- **Replay tests**: press `r` to record landmark-only sessions into `recordings/`; copy one to `tests/fixtures/recordings/` with a `<name>.expect.json` (e.g. `{"presses": 2, "drags": 1}`) to lock its behaviour in `tests/test_replay.py`.
- Press `o`: **settings window** (sliders/toggles for thresholds, speeds, gesture switches, air mouse), or run `python -m visual_agent.settings_ui`. Saves apply on next agent start.
- Tray: `python -m visual_agent.tray` (needs `pystray`) ? Settings / toggle pause / quit agent, via flag files.

## Setup (Python 3.10?3.12 recommended for the legacy fallback; Tasks API also works on newer Python)
MediaPipe wheels may not yet exist for the newest Python (e.g. 3.14) ? use 3.11 if `pip install` fails for `mediapipe`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py            # or: python main.py --camera 1
```

## Controls
| Key / gesture | Action |
|---|---|
| `q` / `Esc` | Quit |
| `d` | Toggle debug landmarks/HUD extras |
| `p` | Pause / resume control |
| `c` | Practice/calibration mode (actions off, Enter saves calibration) |
| `m` | Air-mouse on/off |
| `b` | Draw mode (painter) on/off |
| `t` | Air mouse: trackpad / box mode |
| `s` | Status pill on/off |
| `r` | Record landmarks for replay tests (no video) |
| `f` | Face gate on/off |
| `a` | AR control panel on/off |
| `o` | Open settings window |
| **Rock sign** (index + pinky up), held still 1s | Toggle control ON/OFF (only when face-gated). `gestures.toggle_gesture: open_palm` restores the old palm toggle |
| `Ctrl+Alt+Esc` (from any app) | Pause / resume |
| Index only | Scroll up (proportional to hand distance from centre) |
| Index + middle | Scroll down |
| Pinch | Left click, once per pinch when air mouse is off (`actions.enable_click`, on in shipped config) |
| Index + middle + ring | Fast scroll down |
| Thumb up / thumb down (held) | Volume up / down (`actions.enable_volume`) |
| Open-palm swipe up/down | PageUp / PageDown (`actions.enable_page_keys`) |
| Open-palm swipe left/right | Browser back / forward (Alt+? / Alt+?) |
| Fist, hold 1.2s | Emergency pause |
| Mouse to top-left corner | PyAutoGUI failsafe ? pauses |
| `Ctrl+Alt+Esc` | Global pause/resume (`pynput`, in requirements) |

States shown in HUD: `IDLE ? FACE_GATED ? CONTROL_ACTIVE`, plus `PAUSED` / `ERROR`. Actions fire **only** in `CONTROL_ACTIVE`.

## Permissions by OS
- **Camera:** Windows Settings ? Privacy ? Camera; macOS System Settings ? Privacy & Security ? Camera (grant to Terminal/Python); Linux: ensure user has `/dev/video*` access (e.g. `video` group).
- **Mouse/scroll control (PyAutoGUI):** macOS System Settings ? Privacy & Security ? Accessibility (grant to Terminal/Python); Windows/Linux usually need no extra grant, but run as the same user as the desktop session.
- **Linux display:** PyAutoGUI needs X11 (XWayland may be limited on Wayland).

## Config
Edit `config.yaml`: camera index/size/backend (`auto` = DirectShow first on Windows) and optional fixed `exposure` for dim rooms, `face_gate.grace_seconds` / `hand_keepalive_seconds`, `air_mouse.*` (area size, smoothing, responsiveness), `face_gate.min_face_area_ratio` / `center_tolerance` / `stable_seconds`, gesture hold/pinch/debounce, `scroll.*` (dead-zone, speeds, clamp, cooldown, `smoothing_alpha`), and opt-in `actions.enable_click` / `enable_app_launcher` (app launcher is OS-specific and disruptive, hence off by default).

## Safety design
- No typing, no shell commands, no file deletion, no password-field interaction.
- Multiple faces ? immediately `PAUSED`. Face lost ? paused after a short grace (2 s), or after `hand_keepalive_seconds` while your hand is being tracked. Camera stall ? actions off and mouse button released while it auto-reconnects.
- Action cooldowns/rate-limiting, EMA smoothing, gesture debouncing, scroll dead-zone + per-frame clamp.
- Logs redact any `MUSE_API_KEY` value (see `visual_agent/logging_utils.py`); the core never needs it.

## Tests
```bash
pytest -q
```
Unit tests cover gesture classification, pinch, scroll dead-zone/clamp, EMA/debounce, face gating, and the state machine ? no camera, display, or API key needed.

## Layout
`main.py` entry point ? `visual_agent/` (`camera`, `face_gate`, `hand_tracker`, `gestures`, `actions`, `smoothing`, `state_machine`, `config`, `ui`, `logging_utils`) ? `tests/` ? `config.yaml`
