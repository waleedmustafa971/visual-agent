"""Local visual agent entry point. No cloud, no API key required.

Keys: q/Esc quit, d debug overlay, p pause/resume, c practice/calibration,
m air mouse on/off, b draw mode (painter) on/off, f face gate on/off, o settings.
Global pause hotkey (Ctrl+Alt+Esc) needs optional pynput; otherwise use p / failsafe.
"""
from __future__ import annotations
import argparse, logging, os, subprocess, sys, time
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # before cv2 is imported anywhere
from pathlib import Path
import numpy as np
from visual_agent.actions import ActionExecutor
from visual_agent.airmouse import AirMouseController, region_from_size
from visual_agent.calibration import CalibrationTracker
from visual_agent.camera import Camera, CameraError
from visual_agent.config import load_config, save_config
from visual_agent.face_gate import FaceGate, FaceDetector, drop_hand_boxes, hand_bbox
from visual_agent.gestures import (Gesture, HoldDetector, ScrollCalculator, SwipeDetector, classify_hand,
                                   palm_center, pinch_ratio)
from visual_agent.hand_tracker import HandTracker
from visual_agent.logging_utils import setup_logging
from visual_agent.mouse_driver import MouseDriver
from visual_agent.perf import boost_process
from visual_agent.smoothing import EMA, GestureDebouncer
from visual_agent.state_machine import State, VisualAgentStateMachine
from visual_agent.target_window import get_target_info, is_visual_agent
from visual_agent.ui import draw_air_overlay, draw_camera_status, draw_hud

WINDOW = "Visual Agent (local)"
HAND_LOST_GRACE = 0.15   # s: a 1-4 frame tracking dropout must not break a drag / paint stroke


def build_air_mouse(cfg, sw, sh) -> AirMouseController:
    a = cfg.get("air_mouse", {})
    region = region_from_size(a.get("region_width", 0.42), a.get("region_height", 0.36),
                              (a.get("region_center_x", 0.5), a.get("region_center_y", 0.5)))
    return AirMouseController(sw, sh, region=region, min_cutoff=a.get("smoothing", 1.2),
                              beta=a.get("responsiveness", 0.02), pinch_threshold=cfg["gestures"]["pinch_threshold"],
                              click_freeze_s=a.get("click_freeze_ms", 150) / 1000.0,
                              drag_start_px=a.get("drag_start_px", 20), scroll_step=a.get("scroll_step", 0.035),
                              scroll_invert=a.get("scroll_invert", False), mode=a.get("mode", "mouse"),
                              d_cutoff=a.get("speed_cutoff", 2.0), pinch_release_factor=a.get("pinch_release_factor", 1.3))


def start_hotkey(sm, log):
    try:
        from pynput import keyboard
    except Exception:
        log.info("pynput not installed; global hotkey unavailable (use p key / mouse-to-corner failsafe)")
        return None
    pressed = set()
    ctrl = (keyboard.Key.ctrl_l, keyboard.Key.ctrl_r); alt = (keyboard.Key.alt_l, keyboard.Key.alt_r)
    def _press(k):
        pressed.add(k)
        if keyboard.Key.esc in pressed and any(c in pressed for c in ctrl) and any(a in pressed for a in alt):
            log.info("Pause hotkey pressed"); sm.pause(manual=True)
    listener = keyboard.Listener(on_press=_press, on_release=lambda k: pressed.discard(k)); listener.start()
    return listener


def main() -> int:
    ap = argparse.ArgumentParser(description="Local visual agent (webcam gestures)")
    ap.add_argument("--config", default="config.yaml"); ap.add_argument("--camera", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = setup_logging(cfg["logging"].get("level", "INFO"), cfg["logging"].get("log_file"))
    log.info("Starting visual agent locally (no frames leave this device)")
    boost_process()  # stay fast while another app (e.g. Paint) has focus

    sm = VisualAgentStateMachine(resume_window_seconds=cfg.get("state", {}).get("resume_window_seconds", 30.0))
    gate_cfg = cfg["face_gate"]; g_cfg = cfg["gestures"]; scroll_cfg = cfg["scroll"]; act_cfg = cfg["actions"]
    gate = FaceGate(gate_cfg["min_face_area_ratio"], gate_cfg["center_tolerance"], gate_cfg["stable_seconds"],
                    gate_cfg["enabled"], grace_seconds=gate_cfg.get("grace_seconds", 2.0),
                    hand_keepalive_seconds=gate_cfg.get("hand_keepalive_seconds", 20.0),
                    secondary_face_ratio=gate_cfg.get("secondary_face_ratio", 0.35))
    actions = ActionExecutor(act_cfg["enable_scroll"], act_cfg["enable_click"], act_cfg["enable_app_launcher"],
                             g_cfg["cooldown_ms"], cfg["safety"].get("failsafe", True), on_failsafe=lambda: sm.pause(),
                             scroll_cooldown_ms=scroll_cfg.get("scroll_cooldown_ms", 80))
    scroller = ScrollCalculator(scroll_cfg.get("scroll_dead_zone", scroll_cfg.get("dead_zone", 0.02)),
                                scroll_cfg["max_units_per_frame"], scroll_cfg["smoothing_alpha"],
                                scroll_cfg.get("scroll_up_speed", 12), scroll_cfg.get("scroll_down_speed", 12),
                                scroll_cfg.get("scroll_cooldown_ms", scroll_cfg.get("cooldown_ms", 50)))
    debouncer = GestureDebouncer(g_cfg["gesture_stable_frames"])
    center_smoother = EMA(scroll_cfg["smoothing_alpha"])
    palm_hold = HoldDetector(Gesture.OPEN_PALM, g_cfg["open_palm_hold_seconds"], cooldown_seconds=3.0, release_seconds=0.6)
    fist_hold = HoldDetector(Gesture.FIST, g_cfg["fist_hold_seconds"], cooldown_seconds=3.0, release_seconds=0.6)
    swipe = SwipeDetector()
    driver = MouseDriver(cfg["air_mouse"].get("driver_rate_hz", 125), cfg["air_mouse"].get("follow", 0.45),
                         on_failsafe=lambda: sm.pause())
    sw, sh = driver.screen_size()
    air = build_air_mouse(cfg, sw, sh)
    air_on = bool(cfg["air_mouse"].get("enabled", False))
    listener = start_hotkey(sm, log)

    cam_cfg = cfg["camera"]; cam_index = cam_cfg["index"] if args.camera is None else args.camera
    try:
        import cv2
        camera = Camera(cam_index, cam_cfg["width"], cam_cfg["height"], cam_cfg["mirror"], cam_cfg.get("backend", "auto"),
                        cam_cfg.get("fps", 30), cam_cfg.get("mjpg", False), cam_cfg.get("exposure")).open()
        face = FaceDetector(min_detection_confidence=0.5)
        h_cfg = cfg["hand"]
        hands = HandTracker(h_cfg["max_hands"], h_cfg["min_detection_confidence"], h_cfg["min_tracking_confidence"],
                            min_presence_confidence=h_cfg.get("min_presence_confidence", 0.5))
        log.info("Detector backends: face=%s hand=%s", getattr(face, "backend", "?"), getattr(hands, "backend", "?"))
    except (CameraError, RuntimeError, ImportError) as e:
        sm.set_error(); log.error("%s", e); return 1
    driver.start()

    debug = True; fps = 30.0; prev_t = time.monotonic(); proc_w = 512; frame_idx = 0; cached_boxes = []
    tele_t = time.monotonic(); tele = dict(scroll_calls=0, scroll_units=0, keys=0, clicks=0, lost=0, presses=0)
    tele_pinch = []; was_down = False
    last_hand_seen = -1e9; last_raw = Gesture.NONE; gesture = Gesture.NONE
    landmarks = None; world = None; mp_lm = None
    practice = False; calib = CalibrationTracker(); palm_since = None
    pinch_last = 0.0; pinch_armed = True; pinch_release_since = None; thumb_last = 0.0
    prev_palm = None; palm_speed = 0.0; air_out = None
    target = None; target_t = 0.0; tray_paused = False; pinch_now = 0.0; last_frame = None
    gate_res = gate.evaluate([], time.monotonic())

    try:
        while True:
            frame = camera.read(timeout=0.5)
            now = time.monotonic(); driver.heartbeat()
            if frame is None:
                # Camera stalled / reconnecting: never act on stale data, keep the UI alive.
                driver.release(); air.lost(); landmarks = None
                view = (last_frame // 3) if last_frame is not None else np.zeros((cam_cfg["height"], cam_cfg["width"], 3), np.uint8)
                draw_camera_status(view, camera.status, camera.seconds_since_frame, camera.reconnects)
                cv2.imshow(WINDOW, view)
                if (cv2.waitKey(30) & 0xFF) in (ord("q"), 27): break
                continue
            last_frame = frame
            dt = max(1e-3, now - prev_t); fps = 0.9 * fps + 0.1 * min(120.0, 1 / dt); prev_t = now
            proc = frame
            if frame.shape[1] > proc_w:
                proc = cv2.resize(frame, (proc_w, int(frame.shape[0] * proc_w / frame.shape[1])), interpolation=cv2.INTER_AREA)
            frame_idx += 1

            # ---------------- detection
            new_lm, mp_new = hands.process(proc)
            if new_lm is not None:
                landmarks, mp_lm, world = new_lm, mp_new, hands.last_world; last_hand_seen = now
            elif now - last_hand_seen > HAND_LOST_GRACE:
                landmarks = mp_lm = world = None
            elif new_lm is None:
                tele["lost"] += 1
            hand_recent = now - last_hand_seen < 0.5
            if gate.enabled and (frame_idx % 3 == 1):
                cached_boxes = face.detect(proc)  # face moves slowly; every 3rd frame
            boxes = cached_boxes if gate.enabled else []
            if landmarks is not None and len(boxes) > 1: boxes = drop_hand_boxes(boxes, hand_bbox(landmarks))
            gate_res = gate.evaluate(boxes, now, hand_present=hand_recent)
            if gate_res.enabled and not sm.manual_pause: sm.on_face_stable(now)
            elif not gate_res.enabled: sm.on_face_lost(now)

            raw = Gesture.NONE
            if landmarks is not None:
                if new_lm is not None:
                    raw = classify_hand(landmarks, g_cfg["pinch_threshold"], world=world); last_raw = raw
                    pinch_now = pinch_ratio(world if world is not None else landmarks); tele_pinch.append(pinch_now)
                    if practice: calib.add_pinch(pinch_now)
                    pc = palm_center(landmarks)[:2]
                    if prev_palm is not None: palm_speed = 0.6 * palm_speed + 0.4 * float(np.linalg.norm(pc - prev_palm)) / dt
                    prev_palm = pc
                else:
                    raw = last_raw  # brief dropout: hold last reading
            else:
                prev_palm = None; palm_speed = 0.0
            if practice: calib.add_face(gate_res.area_ratio)
            gesture = debouncer.update(raw) or Gesture.NONE
            act = sm.can_act and not practice
            palm_still = palm_speed < g_cfg.get("palm_hold_max_speed", 0.25)
            # while the air mouse is driving the cursor, hovering with an open hand is normal:
            # require a longer still hold to toggle control off
            palm_hold.hold_seconds = (cfg["air_mouse"].get("palm_toggle_seconds", 2.0) if (air_on and act)
                                      else g_cfg["open_palm_hold_seconds"])
            if gesture == Gesture.OPEN_PALM and palm_still:
                if palm_since is None: palm_since = now
            else: palm_since = None

            # ---------------- actions
            scroll_units = 0; air_out = None
            if landmarks is not None:
                # palm-hold toggle only while the hand is still (moving an open hand must not toggle)
                if palm_hold.update(gesture if palm_still else Gesture.NONE, now) and gate_res.enabled:
                    sm.toggle_control(); log.info("Control toggled -> %s", sm.state.value)
                if g_cfg.get("enable_fist_emergency", True) and fist_hold.update(gesture, now):
                    sm.pause(); log.warning("Fist hold: emergency pause")
                act = sm.can_act and not practice

            if air_on and act and landmarks is not None:
                air_out = air.update(landmarks, world, gesture, raw, now)
                # never press the button on our own preview window (a drag on its title bar
                # starts a Windows modal move loop that freezes the agent)
                over_self = target is not None and is_visual_agent(target.hovered)
                click_ok = act_cfg.get("enable_click", False) and not over_self
                driver.set_target(air_out.target); driver.set_button(air_out.button_down and click_ok)
                if air_out.button_down and not was_down: tele["presses"] += 1
                was_down = air_out.button_down
                if air_out.right_click and click_ok: driver.right_click(); tele["clicks"] += 1
                if air_out.scroll and actions.scroll(air_out.scroll, act, force=True):
                    tele["scroll_calls"] += 1; tele["scroll_units"] += air_out.scroll
            else:
                driver.release()
                if air_on: air.lost()
                if act and landmarks is not None and not air_on:
                    smoothed = center_smoother.update(hands.features(landmarks).center)
                    if gesture == Gesture.PINCH: pinch_release_since = None
                    elif pinch_release_since is None: pinch_release_since = now
                    elif now - pinch_release_since > 0.6: pinch_armed = True
                    sg = swipe.update(smoothed, now) if raw == Gesture.OPEN_PALM else None
                    if sg and act_cfg.get("enable_page_keys", True):
                        key = {Gesture.SWIPE_UP: "pageup", Gesture.SWIPE_DOWN: "pagedown",
                               Gesture.SWIPE_LEFT: "browser_back", Gesture.SWIPE_RIGHT: "browser_forward"}.get(sg)
                        if key and actions.press_key(key, act): tele["keys"] += 1
                        log.info("Swipe %s -> %s", sg.value, key)
                    if gesture in (Gesture.THUMB_UP, Gesture.THUMB_DOWN) and now - thumb_last > 0.25 and act_cfg.get("enable_volume", True):
                        if actions.press_key("volumeup" if gesture == Gesture.THUMB_UP else "volumedown", act): tele["keys"] += 1
                        thumb_last = now
                    scroll_units = scroller.update(gesture, float(smoothed[1]), now)
                    if scroll_units and actions.scroll(scroll_units, act):
                        tele["scroll_calls"] += 1; tele["scroll_units"] += scroll_units
                    if gesture == Gesture.PINCH and pinch_armed and now - pinch_last > 1.0:
                        if actions.click(act): pinch_last = now; pinch_armed = False; tele["clicks"] += 1; log.info("Pinch click")
                        elif not act_cfg.get("enable_click", False): pinch_armed = False

            # ---------------- tray flags / target window (2 Hz)
            if now - target_t >= 0.5:
                target_t = now; target = get_target_info()
                if Path(".agent_quit").exists():
                    Path(".agent_quit").unlink(missing_ok=True); log.info("Quit requested from tray"); break
                pause_flag = Path(".agent_pause").exists()
                if pause_flag and not tray_paused: sm.pause(manual=True); tray_paused = True; log.info("Paused from tray")
                elif not pause_flag and tray_paused:
                    tray_paused = False; sm.manual_pause = False
                    if gate_res.enabled: sm.on_face_stable(now)

            # ---------------- telemetry + adaptive processing size
            if now - tele_t >= 2.0:
                if fps < 18 and proc_w > 384: proc_w -= 64
                elif fps > 27 and proc_w < 512: proc_w += 64
                log.info("telemetry state=%s gesture=%s gate=%s air=%s scroll_calls=%d scroll_units=%d keys=%d clicks=%d "
                         "lost_frames=%d cam=%s reconnects=%d fps=%.0f presses=%d pinch_min=%.2f pinch_med=%.2f",
                         sm.state.value, gesture.value, gate_res.reason,
                         (air_out.status if air_out else ("on" if air_on else "off")), tele["scroll_calls"],
                         tele["scroll_units"], tele["keys"], tele["clicks"], tele["lost"], camera.status, camera.reconnects, fps,
                         tele["presses"], min(tele_pinch) if tele_pinch else -1, float(np.median(tele_pinch)) if tele_pinch else -1)
                tele_t = now; tele = dict.fromkeys(tele, 0); tele_pinch = []

            # ---------------- HUD
            if not gate_res.enabled: hud_reason = f"{gate_res.reason} - centre your face (f = face gate off)"
            elif sm.state != State.CONTROL_ACTIVE: hud_reason = "FACE OK - HOLD OPEN PALM STILL 1s TO ENABLE CONTROL"
            else: hud_reason = ""
            hold_pct = int(min(1.0, (now - palm_since) / max(0.1, palm_hold.hold_seconds)) * 100) if palm_since else 0
            if practice:
                extra = ["PRACTICE MODE - ACTIONS OFF (c to exit, Enter saves calibration)",
                         f"Face area {gate_res.area_ratio:.3f} (min {gate.min_face_area_ratio})  Pinch ratio {pinch_now:.2f} (thr {g_cfg['pinch_threshold']})",
                         f"Gesture: {gesture.value}   Palm hold: {hold_pct}%", calib.summary()]
            else:
                extra = []
                if air_on:
                    mode = "DRAW (b)" if air.mode == "draw" else "MOUSE"
                    extra.append(f"AIR {mode}: {air_out.status if air_out else 'waiting for control/hand'}"
                                 + ("  [physical mouse - yielding]" if driver.overridden else "")
                                 + ("  [clicks off over this window]" if target and is_visual_agent(target.hovered) else ""))
                    if air.mode == "mouse": extra.append("pinch=click/drag  thumb+middle=right  V=scroll  fist=hold")
                    else: extra.append("index only = draw   two fingers / open hand = move without drawing")
                if target:
                    fk = target.focused + "  <-- keys ignored here" if is_visual_agent(target.focused) else target.focused
                    extra += [f"Keys -> {fk or '?'}", f"Scroll -> {target.hovered or '?'}"]
                if palm_since: extra.append(f"Palm hold: {hold_pct}%")
                if gate_res.reason.startswith("FACE H"): extra.append(gate_res.reason)
                if camera.reconnects: extra.append(f"camera auto-reconnected {camera.reconnects}x")
            draw_hud(frame, sm.state, gesture, fps, scroll_units, boxes if debug else None, debug, hud_reason, extra)
            if air_on:
                draw_air_overlay(frame, air.region, air_out.anchor if air_out else None,
                                 bool(air_out and air_out.button_down), air.mode)
            if debug and mp_lm is not None: hands.draw(frame, mp_lm)
            cv2.imshow(WINDOW, frame)

            # ---------------- keys
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27): break
            if key == ord("d"): debug = not debug
            if key == ord("p"): sm.toggle_pause(face_stable=gate_res.enabled); driver.release()
            if key == ord("c"):
                practice = not practice; driver.release(); log.info("Practice mode %s", practice)
                if not practice: log.info("Calibration: %s", calib.summary())
            if key == ord("m"):
                air_on = not air_on; air.reset(); driver.release(); log.info("Air mouse %s (%s)", air_on, air.mode)
            if key == ord("b"):
                air.set_mode("mouse" if air.mode == "draw" else "draw"); air_on = True; driver.release()
                log.info("Air mouse mode -> %s", air.mode)
            if key == ord("f"):
                gate.enabled = not gate.enabled; gate.reset(); log.info("Face gate %s", "on" if gate.enabled else "off")
            if key == ord("o"): subprocess.Popen([sys.executable, "-m", "visual_agent.settings_ui"])
            if key == 13 and practice:
                rec = calib.recommendations()
                if "min_face_area_ratio" in rec:
                    cfg["face_gate"]["min_face_area_ratio"] = rec["min_face_area_ratio"]; gate.min_face_area_ratio = rec["min_face_area_ratio"]
                if "pinch_threshold" in rec:
                    g_cfg["pinch_threshold"] = rec["pinch_threshold"]
                    air.left.threshold = air.right.threshold = rec["pinch_threshold"]
                if rec: save_config(cfg, args.config); log.info("Calibration saved: %s", rec)
            if not sm.can_act: driver.release()
    except KeyboardInterrupt:
        pass
    finally:
        driver.stop(); camera.release(); face.close(); hands.close()
        try: cv2.destroyAllWindows()
        except Exception: pass
        if listener: listener.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
