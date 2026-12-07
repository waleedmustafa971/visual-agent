# Changelog

## v0.5.0 (2026-12-07) - AR control panel + drawing sheet
- **AR control panel** in the camera preview (`visual_agent/ar_panel.py`, `ar_panel` config, key `a`):
  a floating **TOOLS** button at the top right. *Touch* = point with your index finger (index only,
  or index + middle) and hold still for `dwell_seconds` (a ring or bar fills while you hold); open hand,
  fist and pinch never touch. Touching TOOLS opens the Tools menu; the X closes it.
- **Starter tool: Drawing sheet**: a translucent paper sheet floating in the camera view.
  Index finger only = draw, two fingers / open hand = move without drawing (pen down/up needs 2
  frames, so one misread frame never starts or breaks a stroke; fingertip filtered with One Euro).
  Toolbar: 5 colours, pen size (S/M/L), eraser, clear (longer hold), save PNG to `drawings/`
  (git-ignored), close (drawing kept for the session). The pen is blocked for 0.6 s after opening
  so the finger that touched the tile does not scribble.
- **The panel captures the hand**: while the menu or a tool is open (or the finger rests on TOOLS)
  air mouse, scroll, swipes and clicks are suspended, so touching AR buttons never acts on the
  desktop. The closed TOOLS button ignores the finger while an air-mouse drag is in progress.
- The panel is local UI only (no OS actions), so it works in any control state.
- **Pinch to draw** (`ar_panel.pen: pinch`, default): pointing-to-draw joined everything into one line
  because a half-raised middle finger still reads as INDEX_ONLY, so the pen never lifted. Now pinch =
  pen down, open = pen up, with hysteresis (press < threshold, release > 1.5x) so wobbly strokes stay
  whole; the nib sits between thumb and index so opening leaves no tail. `pen: point` keeps the old mode.
- **Windows apps in AR** (`visual_agent/ar_app.py`; Tools menu: Windows Paint): the real app is
  captured live (PrintWindow, works while covered) and shown as a window inside the camera view, under
  your hand. Modern apps ignore posted mouse messages, so input is real: the app's window is placed
  exactly behind the panel (same size; the view grows if the app has a minimum size, Paint ~1040x740)
  and the preview is made topmost + click-through during the session. Air mouse for apps: absolute,
  cursor at the pinch point (`anchor="nib"`), press pinned to where the nib was 120 ms before the pinch
  (fingers drift while closing), cursor clamped to the app. Verified live: a real drag through the
  preview draws in Paint. Replaces a first full-screen "AR Paint" attempt (toolbar clicks were not
  usable and full screen got in the way).
- **Hold-to-click in AR apps** (after real use: pinch-to-select was slow and hard): point with the index
  finger and hold still `app_dwell_seconds` (0.7 s) -> one click, ring at the cursor; the cursor is pinned
  once you settle so the click lands under the ring; moving cancels; no repeat until you move away.
  Pinch + move still draws / drags. App cursor = index fingertip (`anchor="tip"`). `MouseDriver.click()`.
  Hold-to-click starts 0.8 s after the app is in place (live log showed the finger still holding the
  app's tile clicked inside Paint 0.3 s after it appeared).
- **Open windows picker** (Tools menu, first): a frosted-glass panel (blurred, tinted camera behind
  rounded panels) with live thumbnails of open windows, 3x2 per page, hovered tile lifts, hold to open.
  `ar_app.WindowCatalog` lists windows (skips our own, hidden/cloaked, tool windows, desktop, taskbar)
  and captures one thumbnail per tick only while the picker is open. Any window can be taken into AR
  (`ARAppSession(hwnd=...)`); its placement (incl. maximised) is saved and restored afterwards. Windows
  that cannot be moved (elevated apps) end the session with a message. AR app windows now have rounded
  corners. Verified live with a throwaway window: placed within 1 px, captured 1:1, restored exactly.
- DPI: `ar_app` sets the process DPI-aware itself (this display runs at 150%; an unaware process put
  windows ~90 px off the panel).
- **Pinch to draw in desktop Draw mode** too (`air_mouse.draw_pen: pinch`, default; `point` = old
  behaviour): same one-line problem as the sheet. The nib is the thumb-index midpoint.
- The AR panel ignores the hand while the preview window is covered or minimised (`apps.window_visible`),
  so an invisible menu can never capture the hand while you paint.
- Fixed (first live run of the picker): the picker opened under a still-resting finger and the tile
  beneath was picked 0.7 s later (twice). Now whatever is under the finger when a view opens is ignored
  until the finger leaves it.
- Fixed: frame rate fell to 9-16 fps with the picker or an AR app open. Glass blurs a quarter-size copy,
  tiles on glass are tinted (not re-blurred), thumbnails are scaled once per capture and rounded
  corners mask only the four corners: picker 233 ms -> 5.5 ms per frame, AR app paste 30 ms -> 1.2 ms.
- 111 unit tests.

## v0.4.0 (2026-12-04) - Trackpad air mouse, learned pinch threshold, usability
- **Less lag**: 30 ms cursor prediction while moving with the button up (never while dragging or
  drawing); face detection ~7 Hz while a hand is tracked (was every 3rd frame). Note: MediaPipe's
  VIDEO mode already tracks the hand ROI internally, so no extra cropping was added.
- **Safer on/off**: control toggles with a **rock sign** held still 1 s (`gestures.toggle_gesture`,
  `open_palm` restores the old behaviour); **Ctrl+Alt+Esc** pause/resume from any app (`pynput`
  now in requirements).
- **Status pill**: always-on-top, click-through, never-focused state display (`ui.status_overlay`, key `s`).
- **Auto Draw mode** when a paint app is focused (process names first; titles only for web apps).
- **Live settings**: `config.yaml` is watched and applied without restart (except camera/hand model).
- **One-click launch**: `run.bat`; opt-in start with Windows (`visual_agent.startup`, settings button).
- **Replay tests**: `r` records landmark-only sessions; `tests/test_replay.py` replays fixtures
  (`tests/fixtures/recordings/*.jsonl` + `.expect.json`); synthetic click/drag/pointing fixture included.
- **Trackpad mode** (default, `air_mouse.motion: relative`; `t` toggles box mode): the cursor
  moves by hand displacement with pointer acceleration (slow = precise, flick = far), fist =
  lift/clutch, re-syncs to the real cursor after hand loss or physical-mouse use, never sticks at
  screen edges. Simulated: same 8% hand travel -> ~230 px slow vs ~750 px flick; 3% slow -> ~50 px.
- **Learned pinch threshold** (`air_mouse.adaptive_pinch: true`): keeps the threshold between the
  user's pinched median and open-hand low tail, bounded 0.22-0.38, rate-limited, only on clean
  samples (fists / thumb+middle excluded), release kept below open readings; persisted in
  `pinch_profile.json` (git-ignored). Telemetry logs `pinch_thr=`.
- Settings window: trackpad toggle, precision/flick speeds, adaptive pinch toggle.
- 67 unit tests.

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
