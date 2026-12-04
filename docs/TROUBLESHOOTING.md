# Troubleshooting (all hit & fixed during development)

| Symptom | Cause | Fix / what to check |
|---|---|---|
| "FACE NOT DETECTED" at normal distance | Face area ~0.07 < old 0.08 minimum; short-range model | Full-range/Tasks model, `min_face_area_ratio: 0.045` in config, or calibrate with `c` + Enter |
| Control turns itself off mid-use | Palm gesture flickered for 1 frame and re-armed the 1s hold toggle | Holds now need a sustained 0.6s hand-lowered release to re-arm; lower your hand fully between palms |
| Gestures scroll but page doesn't move | Mouse cursor over a non-scrollable window (wheel follows the cursor), or page already at top for scroll-up | Hover the target app; try index+middle (down) first; watch the HUD `Scroll ->` line |
| Swipes/volume/thumb "not working" | Key events go to the **focused** window, which was the camera window | Click into the target app first; HUD shows `Keys -> ...` and warns if it's the agent itself |
| Random clicks | Pinch misread ordinary pointing; also clicked UI buttons (spawned extra trays) | Threshold 0.22, scale-invariant ratio, 0.6s release re-arm, 1.5s cooldown; tray has a single-instance lock. Disable with `actions.enable_click: false` |
| Low FPS (~10) | Two models on a 1280x720 frame | 640x480 capture, detection on a 512px (adaptive 416-640px) copy, face every 3rd frame |
| `mediapipe has no attribute 'solutions'` | MediaPipe >= 0.10.22 removed the legacy API | Use the Tasks models (default now), or Python 3.10-3.12 + `mediapipe<=0.10.21` for legacy |
| No camera / permission denied | OS permission or another app holding the camera | Windows Settings > Privacy > Camera; close other camera apps; try `--camera 1` |
| Python 3.14 install fails | No MediaPipe wheels for 3.14 in this env | Use Python 3.12 (`.venv312` here); Tasks API also works on 3.13 |
| App closed by itself / "Failed to read camera frame" (<= v0.2) | One failed read ended the loop | v0.3 auto-reconnects; HUD shows "CAMERA RECONNECTING". If it persists, close Teams/Zoom/Camera app, or set `camera.backend: msmf` |
| Fast movements missed, FPS 9-14 | Camera read + both models on one thread; dim light lowers webcam FPS | v0.3 threaded capture (~30 FPS). In dim rooms set `camera.exposure: -6` (try -5..-7) to lock 30 FPS |
| Control keeps pausing ("MULTIPLE FACES", "TOO SMALL", hand over face) | Single missed detection paused instantly; tight short-range face boxes | v0.3 grace + hand keepalive + small-face filter; lower `min_face_area_ratio` or press `f` to disable the gate |
| Air mouse clicks by itself | 2D pinch ratio + threshold 0.41 matched ordinary pointing | v0.3 uses 3D world landmarks, threshold 0.30 with hysteresis; recalibrate with `c` + Enter if needed |
| Can't draw in Paint | Old air mouse had no button-hold/drag | v0.3: pinch-and-move drags, or press `b` for Draw mode (index finger = pen) |
| Cursor can't reach screen edges / jitters | Fingertip anchor, frame-wide mapping, fixed EMA | v0.3 palm anchor + active box + One Euro; shrink `air_mouse.region_width/height` to reach edges with less movement |
| Agent seems paused after tray use | `.agent_pause` flag file left behind | Remove `.agent_pause` / `.agent_quit`, or toggle pause from the tray again |

Diagnostics: `visual_agent.log` contains 2-second telemetry lines
(`state= gesture= gate= scroll_calls= keys= clicks= fps=`) ? they pinpoint whether a
problem is detection, gating, or the target window.
