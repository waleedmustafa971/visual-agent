# Roadmap / pick up here next time

## Current state (v0.5.0, 2026-12-07)
v0.5 added the AR control panel (TOOLS button in the preview, point + hold to touch) with a
drawing-sheet tool. Adding a tool = add it to `ar_panel.TOOLS`, open it in `ARPanel._open_tool`,
give it buttons in `ARPanel.buttons()` and a renderer. Tool ideas: sticky notes, calculator,
timer, colour picker from the camera image, shape snapping on the sheet, undo.

## Current state (v0.4.0, 2026-12-04)
v0.4 added trackpad mode, learned pinch threshold, prediction, rock-sign toggle + global hotkey,
status pill, auto Draw mode, live settings, run.bat/startup, replay tests (67 tests).
Remaining ideas: per-app gesture profiles beyond Draw, two-hand support, packaging (PyInstaller),
real-user replay fixtures (record with `r`).

## Previous state (v0.3.0, 2026-12-04)
v0.3 fixed camera drops (threaded + auto-reconnect), face-gate cut-outs, false pinch clicks,
and made the air mouse practical (palm anchor, One Euro, pinch drag, right click, V-scroll)
with a Draw mode for Paint. 48 unit tests. Next: tune defaults from real-use telemetry
(`lost_frames=`, `air=` in the log), then the items below (air-mouse v2 drag is done).

## Previous state (v0.2.0, 2026-11-30)
Working end-to-end on this laptop (Windows, Python 3.12 venv `.venv312`):
scroll (index / index+middle / three-finger), palm toggle, palm swipes -> page/browser keys,
thumb volume, pinch click, fist emergency pause, air-mouse mode, practice/calibration,
settings UI + tray. 31 unit tests pass. Known-good launch:

```powershell
.\.venv312\Scripts\python.exe download_models.py   # once
.\.venv312\Scripts\python.exe main.py
.\.venv312\Scripts\python.exe demo_scroll.py      # safe visible scroll target
```

## Suggested next steps (in order)
1. **Guided first-run wizard**: auto-start in practice mode, walk the user through each
   gesture with on-screen prompts ("show open palm", "pinch"), then save calibration ?
   turns the manual `c` + Enter flow into a 60-second setup.
2. **Per-app gesture profiles**: e.g. browser profile (swipes = tab next/prev),
   reader profile (swipes = page), media profile (thumb = volume, palm swipe = seek).
   Detect via `target_window` focused process name.
3. **Air-mouse v2**: pinch-drag (mouse down while pinched >0.35s), cursor speed setting,
   click lock; right now air mouse is move + click only.
4. **Two-hand support** (max_hands=2): one hand = mode selector, other = action hand.
5. **Performance**: GPU delegate for Tasks on supported hardware; process hand ROI only
   once a hand is locked; drop to 416px sooner on weak CPUs.
6. **Packaging**: PyInstaller single-folder build + `run.bat`/`run.sh` so no venv knowledge
   is needed; bundle models with a first-run download prompt.
7. **Tray/settings polish**: live-apply settings without agent restart (watch config mtime
   in the main loop and rebuild gate/scroller), single combined settings+tray process.
8. **Replay tests**: record landmark sequences (no video) and replay them through
   `classify_hand` in CI for regression coverage of real-user gesture quirks.

## Known limitations
- Pinch/thumb classification is heuristic; unusual hand orientations can still misread.
  Mitigation today: strict thresholds + cooldowns; see calibration.
- Key actions require the target app to be focused (OS rule) ? HUD shows the focus target.
- Air mouse has no drag yet. App launcher gesture remains intentionally unimplemented
  (config flag only) because it is OS-specific and disruptive.
- Legacy fallback needs Python <= 3.12 + mediapipe <= 0.10.21; Tasks path is the future.
