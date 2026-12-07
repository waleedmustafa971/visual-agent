"""Local visual agent entry point. No cloud, no API key required.

Keys: q/Esc quit, d debug overlay, p pause/resume, c practice/calibration,
m air mouse on/off, b draw mode (painter) on/off, t trackpad/box, f face gate on/off,
s status pill on/off, r record landmarks (replay tests), o settings, a AR panel on/off.
AR panel: point your index finger at the TOOLS button in the preview and hold to open tools
(starter tool: a drawing sheet inside the camera view).
Global pause hotkey Ctrl+Alt+Esc (toggles pause from any app; needs pynput).
config.yaml changes are applied live while running.
"""
from __future__ import annotations
import argparse, logging, os, subprocess, sys, time
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # before cv2 is imported anywhere
from pathlib import Path
import numpy as np
from visual_agent.actions import ActionExecutor
from visual_agent.airmouse import AirMouseController, region_from_size
from visual_agent import ar_app
from visual_agent.apps import window_visible
from visual_agent.ar_panel import ARPanel, _paste_rounded, _rounded_border
from visual_agent.calibration import CalibrationTracker
from visual_agent.camera import Camera, CameraError
from visual_agent.config import load_config, save_config
from visual_agent.face_gate import FaceGate, FaceDetector, drop_hand_boxes, hand_bbox
from visual_agent.gestures import (AdaptivePinchThreshold, Gesture, HoldDetector, ScrollCalculator, SwipeDetector, classify_hand,
                                   palm_center, pinch_ratio)
from visual_agent.hand_tracker import HandTracker
from visual_agent.logging_utils import setup_logging
from visual_agent.mouse_driver import MouseDriver
from visual_agent.perf import boost_process
from visual_agent.smoothing import EMA, GestureDebouncer
from visual_agent.state_machine import State, VisualAgentStateMachine
from visual_agent.recorder import LandmarkRecorder
from visual_agent.status_overlay import StatusOverlay, status_text
from visual_agent.target_window import app_matches, get_target_info, is_visual_agent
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
                              d_cutoff=a.get("speed_cutoff", 2.0), pinch_release_factor=a.get("pinch_release_factor", 1.3),
                              motion=a.get("motion", "relative"), slow_gain=a.get("trackpad_slow_gain", 0.4),
                              fast_gain=a.get("trackpad_fast_gain", 2.2), accel_low=a.get("trackpad_accel_low", 300),
                              accel_high=a.get("trackpad_accel_high", 2500), rest_speed=a.get("trackpad_rest_speed", 40),
                              prediction_s=a.get("prediction_ms", 30) / 1000.0, draw_pen=a.get("draw_pen", "pinch"))


def build_ar_panel(cfg, log) -> ARPanel:
    a = cfg.get("ar_panel", {})
    return ARPanel(a.get("enabled", True), a.get("dwell_seconds", 0.6), a.get("save_dir", "drawings"),
                   a.get("sheet_opacity", 0.82), log=log, pen_mode=a.get("pen", "pinch"),
                   pinch_threshold=cfg["gestures"]["pinch_threshold"], tools=a.get("tools", ["windows", "paint", "sheet"]))


def toggle_gesture(g_cfg):
    return Gesture.OPEN_PALM if str(g_cfg.get("toggle_gesture", "rock")).lower() == "open_palm" else Gesture.ROCK


def toggle_hint(g):
    return "hold ROCK sign (index+pinky up) still 1s" if g == Gesture.ROCK else "hold open palm still 1s"


PINCH_PROFILE = Path("pinch_profile.json")


def load_pinch_profile(adapt, log):
    try:
        import json
        if PINCH_PROFILE.exists():
            adapt.load(json.loads(PINCH_PROFILE.read_text(encoding="utf-8")))
            log.info("Loaded learned pinch threshold %.3f (release %.3f)", adapt.threshold, adapt.release)
    except Exception as e:
        log.warning("could not read %s: %s", PINCH_PROFILE, e)


def save_pinch_profile(adapt, log):
    if not adapt.learned: return
    try:
        import json
        PINCH_PROFILE.write_text(json.dumps(adapt.state(), indent=2), encoding="utf-8")
        log.info("Saved learned pinch profile %s", adapt.state())
    except Exception as e:
        log.warning("could not save %s: %s", PINCH_PROFILE, e)


def start_hotkey(requests, log):
    """Ctrl+Alt+Esc from any app -> appends "pause" to `requests` (handled in the main loop)."""
    try:
        from pynput import keyboard
    except Exception:
        log.info("pynput not installed; global hotkey unavailable (use p key / mouse-to-corner failsafe)")
        return None
    pressed = set()
    ctrl = (keyboard.Key.ctrl_l, keyboard.Key.ctrl_r); alt = (keyboard.Key.alt_l, keyboard.Key.alt_r)
    def _press(k):
        if k in pressed: return  # key auto-repeat
        pressed.add(k)
        if keyboard.Key.esc in pressed and any(c in pressed for c in ctrl) and any(a in pressed for a in alt):
            log.info("Pause hotkey pressed"); requests.append("pause")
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
    toggle_g = toggle_gesture(g_cfg)
    palm_hold = HoldDetector(toggle_g, g_cfg["open_palm_hold_seconds"], cooldown_seconds=3.0, release_seconds=0.6)
    fist_hold = HoldDetector(Gesture.FIST, g_cfg["fist_hold_seconds"], cooldown_seconds=3.0, release_seconds=0.6)
    swipe = SwipeDetector()
    driver = MouseDriver(cfg["air_mouse"].get("driver_rate_hz", 125), cfg["air_mouse"].get("follow", 0.45),
                         on_failsafe=lambda: sm.pause())
    sw, sh = driver.screen_size()
    air = build_air_mouse(cfg, sw, sh)
    air_on = bool(cfg["air_mouse"].get("enabled", False))
    adaptive = bool(cfg["air_mouse"].get("adaptive_pinch", True))
    adapt = AdaptivePinchThreshold(g_cfg["pinch_threshold"], cfg["air_mouse"].get("pinch_release_factor", 1.3))
    if adaptive:
        load_pinch_profile(adapt, log); air.set_pinch_threshold(adapt.threshold, adapt.release)
    pinch_thr = adapt.threshold if adaptive else g_cfg["pinch_threshold"]
    hotkey_requests = []; listener = start_hotkey(hotkey_requests, log)
    overlay = StatusOverlay(cfg.get("ui", {}).get("status_overlay", True)).start()
    recorder = LandmarkRecorder()
    ar = build_ar_panel(cfg, log)
    auto_draw = bool(cfg["air_mouse"].get("auto_draw", True)); auto_switched = False; manual_lock = None
    cfg_path = Path(args.config)
    def _mtime():
        try: return cfg_path.stat().st_mtime
        except OSError: return None
    cfg_mtime = _mtime(); cfg_check_t = 0.0

    def reload_config():
        """Apply config.yaml edits (settings window, manual edits) without restarting."""
        nonlocal cfg, gate_cfg, g_cfg, scroll_cfg, act_cfg, scroller, debouncer, palm_hold, toggle_g, air, air_on, \
            adaptive, pinch_thr, auto_draw
        new = load_config(args.config); old = cfg
        ng, og = new["face_gate"], old["face_gate"]
        gate.min_face_area_ratio = float(ng["min_face_area_ratio"]); gate.center_tolerance = float(ng["center_tolerance"])
        gate.stable_seconds = float(ng["stable_seconds"]); gate.grace_seconds = float(ng.get("grace_seconds", 2.0))
        gate.hand_keepalive_seconds = float(ng.get("hand_keepalive_seconds", 20.0))
        gate.secondary_face_ratio = float(ng.get("secondary_face_ratio", 0.35))
        if ng["enabled"] != og["enabled"]: gate.enabled = bool(ng["enabled"]); gate.reset()
        na_, sc, ga = new["actions"], new["scroll"], new["gestures"]
        actions.enable_scroll = na_["enable_scroll"]; actions.enable_click = na_["enable_click"]
        actions.enable_app_launcher = na_["enable_app_launcher"]; actions.cooldown = ga["cooldown_ms"] / 1000.0
        actions.scroll_cooldown = sc.get("scroll_cooldown_ms", 80) / 1000.0
        scroller = ScrollCalculator(sc.get("scroll_dead_zone", sc.get("dead_zone", 0.02)), sc["max_units_per_frame"],
                                    sc["smoothing_alpha"], sc.get("scroll_up_speed", 12), sc.get("scroll_down_speed", 12),
                                    sc.get("scroll_cooldown_ms", sc.get("cooldown_ms", 50)))
        if ga["gesture_stable_frames"] != old["gestures"]["gesture_stable_frames"]:
            debouncer = GestureDebouncer(ga["gesture_stable_frames"])
        if toggle_gesture(ga) != toggle_g:
            toggle_g = toggle_gesture(ga)
            palm_hold = HoldDetector(toggle_g, ga["open_palm_hold_seconds"], cooldown_seconds=3.0, release_seconds=0.6)
        fist_hold.hold_seconds = float(ga["fist_hold_seconds"])
        na, oa = new["air_mouse"], old["air_mouse"]
        mode, motion = air.mode, air.motion
        air = build_air_mouse(new, sw, sh)
        if na.get("mode") == oa.get("mode"): air.set_mode(mode)
        if na.get("motion") == oa.get("motion"): air.set_motion(motion)
        adaptive = bool(na.get("adaptive_pinch", True))
        if ga["pinch_threshold"] != old["gestures"]["pinch_threshold"]:
            adapt.load({"threshold": ga["pinch_threshold"]})
        pinch_thr = adapt.threshold if adaptive else ga["pinch_threshold"]
        air.set_pinch_threshold(pinch_thr, adapt.release if adaptive else None)
        if na.get("enabled") != oa.get("enabled"): air_on = bool(na.get("enabled"))
        driver.follow = min(1.0, max(0.05, float(na.get("follow", 0.6))))
        driver.period = 1.0 / max(30.0, float(na.get("driver_rate_hz", 125)))
        auto_draw = bool(na.get("auto_draw", True))
        if new.get("ui", {}).get("status_overlay", True) != old.get("ui", {}).get("status_overlay", True):
            overlay.set_visible(bool(new.get("ui", {}).get("status_overlay", True)))
        nar, oar = new.get("ar_panel", {}), old.get("ar_panel", {})
        if nar.get("enabled", True) != oar.get("enabled", True): ar.set_enabled(nar.get("enabled", True))
        ar.dwell = float(nar.get("dwell_seconds", 0.6)); ar.save_dir = nar.get("save_dir", "drawings")
        ar.sheet_opacity = float(nar.get("sheet_opacity", 0.82))
        ar.pen_mode = "point" if str(nar.get("pen", "pinch")).lower() == "point" else "pinch"
        ar.set_tools(nar.get("tools", ["windows", "paint", "sheet"]))
        if new["camera"] != old["camera"] or new["hand"] != old["hand"]:
            log.warning("camera / hand-model settings change on next start")
        cfg = new; gate_cfg = ng; g_cfg = ga; scroll_cfg = sc; act_cfg = na_
        driver.release()
        log.info("Config reloaded live from %s", cfg_path)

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
    ar_visible = True
    # AR app session (a real Windows app shown inside the camera view; see visual_agent/ar_app.py)
    app = None; app_air = None; app_geom = None; app_panel = None; app_t = 0.0; preview_prev = None; app_display = None
    app_scale = 1.85; app_fit_warned = False; catalog = None
    app_dwell = ar_app.DwellClicker(cfg.get("ar_panel", {}).get("app_dwell_seconds", 0.7))
    app_ready_at = None   # when the app was first in place; hold-to-click waits a moment after it

    def build_app_air():
        """Air mouse for AR apps: absolute, cursor at the pinch point (nib), precise clicks."""
        c = build_air_mouse(cfg, sw, sh); c.set_mode("mouse"); c.set_motion("absolute")
        c.anchor_mode = "tip"; c.prediction_s = 0.0   # cursor on the index fingertip
        c.set_pinch_threshold(pinch_thr, adapt.release if adaptive else None)
        return c

    def end_app(reason):
        nonlocal app, app_air, app_geom, app_panel, app_display
        if app is None: return
        app.stop(); driver.release()
        try:
            geo = ar_app.image_rect_on_screen(WINDOW)
            if geo: ar_app.set_click_through(geo[2], False)
            if preview_prev: cv2.moveWindow(WINDOW, *preview_prev)
        except Exception as e:
            log.warning("could not restore the preview window: %s", e)
        if ar.view == "app": ar.close()
        log.info("AR app %s closed (%s)", app.label, reason)
        app = app_air = app_geom = app_panel = app_display = None
    target = None; target_t = 0.0; tray_paused = False; pinch_now = 0.0; last_frame = None; last_face_t = -1e9
    gate_res = gate.evaluate([], time.monotonic())

    try:
        while True:
            frame = camera.read(timeout=0.5)
            now = time.monotonic(); driver.heartbeat()
            if hotkey_requests:
                hotkey_requests.clear(); sm.toggle_pause(face_stable=gate_res.enabled); driver.release()
                log.info("Hotkey: %s", "paused" if sm.state == State.PAUSED else "resumed")
            if frame is None:
                overlay.update(*status_text(sm.state.value, camera_ok=False))
                # Camera stalled / reconnecting: never act on stale data, keep the UI alive.
                driver.release(); air.lost(); ar.lost(); landmarks = None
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
            # face moves slowly: ~10 Hz, ~7 Hz while a hand is tracked (more CPU for the hand model)
            if gate.enabled and now - last_face_t >= (0.15 if hand_recent else 0.1):
                cached_boxes = face.detect(proc); last_face_t = now
            boxes = cached_boxes if gate.enabled else []
            if landmarks is not None and len(boxes) > 1: boxes = drop_hand_boxes(boxes, hand_bbox(landmarks))
            gate_res = gate.evaluate(boxes, now, hand_present=hand_recent)
            if gate_res.enabled and not sm.manual_pause: sm.on_face_stable(now)
            elif not gate_res.enabled: sm.on_face_lost(now)

            raw = Gesture.NONE
            if landmarks is not None:
                if new_lm is not None:
                    raw = classify_hand(landmarks, pinch_thr, world=world); last_raw = raw
                    pinch_now = pinch_ratio(world if world is not None else landmarks); tele_pinch.append(pinch_now)
                    if practice: calib.add_pinch(pinch_now)
                    pc = palm_center(landmarks)[:2]
                    if prev_palm is not None: palm_speed = 0.6 * palm_speed + 0.4 * float(np.linalg.norm(pc - prev_palm)) / dt
                    prev_palm = pc
                else:
                    raw = last_raw  # brief dropout: hold last reading
            else:
                prev_palm = None; palm_speed = 0.0
            if recorder.active:  # landmarks only, never images
                recorder.write(now, new_lm, hands.last_world if new_lm is not None else None, raw.value)
            if practice: calib.add_face(gate_res.area_ratio)
            gesture = debouncer.update(raw) or Gesture.NONE
            act = sm.can_act and not practice
            palm_still = palm_speed < g_cfg.get("palm_hold_max_speed", 0.25)
            # while the air mouse is driving the cursor, hovering with an open hand is normal:
            # require a longer still hold to toggle control off
            palm_hold.hold_seconds = (cfg["air_mouse"].get("palm_toggle_seconds", 2.0)
                                      if (air_on and act and toggle_g == Gesture.OPEN_PALM) else g_cfg["open_palm_hold_seconds"])
            if gesture == toggle_g and palm_still:
                if palm_since is None: palm_since = now
            else: palm_since = None

            # ---------------- AR control panel (local UI only; works in any state, never acts on the OS)
            # touching it captures the hand: desktop actions are suspended so nothing behind the preview is hit
            if ar.view == "picker":          # live thumbnails of open windows, only while the picker is open
                if catalog is None: catalog = ar_app.WindowCatalog().start()
                ar.picker_items = catalog.items
            elif catalog is not None:
                catalog.stop(); catalog = None
            fresh = new_lm is not None
            ar_capture = ar.update(landmarks[8][:2] if fresh else None, raw, now,
                                   hand_present=landmarks is not None, busy=was_down,
                                   pinch=pinch_now if fresh else None, thumb=landmarks[4][:2] if fresh else None,
                                   pinch_threshold=pinch_thr, interactive=ar_visible or ar.view == "app")
            for req in ar.pop_requests():
                kind, _, arg = req.partition(":"); session = None
                if app is None and sys.platform == "win32":
                    if kind == "app" and arg in ar_app.APPS: session = ar_app.ARAppSession(arg)
                    elif kind == "window" and arg.lstrip("-").isdigit():   # a window picked in the AR picker
                        session = ar_app.ARAppSession(hwnd=int(arg), label=ar.app or "Window")
                if session is not None:
                    app = session.start(); app_air = build_app_air(); app_geom = None
                    app_dwell = ar_app.DwellClicker(cfg.get("ar_panel", {}).get("app_dwell_seconds", 0.7))
                    app_ready_at = None
                    driver.release()
                    geo = ar_app.image_rect_on_screen(WINDOW)
                    if geo:   # remember where the preview was; it grows and moves to the top of the screen
                        preview_prev = (geo[0][0] - 8, geo[0][1] - 31)
                    app_scale = float(cfg.get("ar_panel", {}).get("app_scale", 1.85)); app_fit_warned = False
                    cv2.moveWindow(WINDOW, max(0, (sw - int(frame.shape[1] * app_scale)) // 2 - 8), 0)
                    log.info("AR app: opening %s", app.label)
                    # opening an app to use it is a request for control: turn it on if the face is OK
                    if sm.state == State.FACE_GATED: sm.toggle_control(); log.info("Control ON for AR app")
                else:
                    ar.close()
            if app is not None and (ar.view != "app" or app.state in ("closed", "failed")):
                if app.state == "failed" and app.reason: ar._say(app.reason, now, 4.0)
                end_app("closed from AR" if ar.view != "app" else app.state)

            # ---------------- actions
            scroll_units = 0; air_out = None
            if landmarks is not None:
                # toggle (rock sign by default) only while the hand is held still
                if palm_hold.update(gesture if palm_still else Gesture.NONE, now) and gate_res.enabled:
                    sm.toggle_control(); log.info("Control toggled -> %s", sm.state.value)
                if g_cfg.get("enable_fist_emergency", True) and fist_hold.update(gesture, now):
                    sm.pause(); log.warning("Fist hold: emergency pause")
                act = sm.can_act and not practice

            ctl = app_air if app is not None else air      # AR app session has its own mapping
            if (air_on or app is not None) and act and landmarks is not None and not ar_capture \
                    and (app is None or app_panel is not None):
                if ctl.needs_sync or driver.overridden:
                    ctl.sync_cursor(driver.position())  # trackpad continues from the real cursor
                air_out = ctl.update(landmarks, world, gesture, raw, now)
                if adaptive and new_lm is not None and ctl.mode == "mouse" and \
                        adapt.observe(air_out.pinch_sample, ctl.left.pinched):
                    air.set_pinch_threshold(adapt.threshold, adapt.release); pinch_thr = adapt.threshold
                    if app_air is not None: app_air.set_pinch_threshold(adapt.threshold, adapt.release)
                if app is not None and air_out.target is not None:
                    # the cursor never leaves the app: a click outside it would hit a hidden window
                    air_out.target = ar_app.clamp_point(air_out.target, app_panel)
                    # hold-to-click (like the AR panel buttons): point with the index finger and keep still
                    # ...but not until the app is in place + 0.8 s: the finger that held the app's tile is
                    # usually still pointing, and that hold must not carry over into a click in the app
                    if app.placed is not None and app_ready_at is None: app_ready_at = now
                    settled = app_ready_at is not None and now - app_ready_at >= 0.8
                    pointing = (gesture == Gesture.INDEX_ONLY and raw in (Gesture.INDEX_ONLY, Gesture.NONE)
                                and not air_out.button_down and settled)
                    air_out.target, dwell_click = app_dwell.update(air_out.target, pointing, now)
                else:
                    dwell_click = False
                # never press the button on our own preview window (a drag on its title bar
                # starts a Windows modal move loop that freezes the agent). In an AR app session the
                # preview is click-through and the cursor is clamped onto the app instead.
                over_self = app is None and target is not None and is_visual_agent(target.hovered)
                click_ok = act_cfg.get("enable_click", False) and not over_self and (app is None or app.placed is not None)
                driver.set_target(air_out.target); driver.set_button(air_out.button_down and click_ok)
                if air_out.button_down and not was_down: tele["presses"] += 1
                was_down = air_out.button_down
                if air_out.right_click and click_ok: driver.right_click(); tele["clicks"] += 1
                if dwell_click and click_ok: driver.click(); tele["clicks"] += 1; log.info("AR app: hold-to-click at %s", air_out.target)
                if air_out.scroll and actions.scroll(air_out.scroll, act, force=True):
                    tele["scroll_calls"] += 1; tele["scroll_units"] += air_out.scroll
            else:
                driver.release(); was_down = False
                if air_on: air.lost()
                if app_air is not None: app_air.lost(); app_dwell.reset()
                if act and landmarks is not None and not air_on and not ar_capture:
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
                ar_visible = window_visible(WINDOW)   # AR panel ignores the hand while the preview is hidden
                if Path(".agent_quit").exists():
                    Path(".agent_quit").unlink(missing_ok=True); log.info("Quit requested from tray"); break
                pause_flag = Path(".agent_pause").exists()
                if pause_flag and not tray_paused: sm.pause(manual=True); tray_paused = True; log.info("Paused from tray")
                elif not pause_flag and tray_paused:
                    tray_paused = False; sm.manual_pause = False
                    if gate_res.enabled: sm.on_face_stable(now)
                # auto Draw mode when a paint app is focused (manual b overrides until focus changes)
                if target is not None and not is_visual_agent(target.focused):
                    if manual_lock is not None and target.focused_process != manual_lock: manual_lock = None
                    if auto_draw and air_on and manual_lock is None and app is None:
                        a_cfg = cfg["air_mouse"]
                        hit = app_matches(target, a_cfg.get("auto_draw_processes", []), a_cfg.get("auto_draw_titles", []))
                        if hit and air.mode != "draw":
                            air.set_mode("draw"); auto_switched = True; driver.release()
                            log.info("Auto draw mode: %s focused", target.focused_process or target.focused)
                        elif not hit and auto_switched:
                            air.set_mode("mouse"); auto_switched = False; driver.release(); log.info("Auto draw mode off")
                if now - cfg_check_t >= 1.0:
                    cfg_check_t = now; m = _mtime()
                    if m is not None and m != cfg_mtime:
                        cfg_mtime = m
                        try: reload_config()
                        except Exception as e: log.warning("config reload failed (keeping previous settings): %s", e)

            # ---------------- telemetry + adaptive processing size
            if now - tele_t >= 2.0:
                if fps < 18 and proc_w > 384: proc_w -= 64
                elif fps > 27 and proc_w < 512: proc_w += 64
                log.info("telemetry state=%s gesture=%s gate=%s air=%s scroll_calls=%d scroll_units=%d keys=%d clicks=%d "
                         "lost_frames=%d cam=%s reconnects=%d fps=%.0f presses=%d pinch_min=%.2f pinch_med=%.2f pinch_thr=%.3f",
                         sm.state.value, gesture.value, gate_res.reason,
                         (air_out.status if air_out else ("on" if air_on else "off")), tele["scroll_calls"],
                         tele["scroll_units"], tele["keys"], tele["clicks"], tele["lost"], camera.status, camera.reconnects, fps,
                         tele["presses"], min(tele_pinch) if tele_pinch else -1, float(np.median(tele_pinch)) if tele_pinch else -1,
                         air.left.threshold)
                tele_t = now; tele = dict.fromkeys(tele, 0); tele_pinch = []

            # ---------------- AR app session: layout + render (the real app inside the camera view)
            if app is not None:
                # apps can refuse to shrink (Paint: ~1040x740). Grow the camera view until the panel is
                # exactly the app's real size, so what you see and where the clicks land stay identical.
                if app_panel is not None and app.placed == app_panel and app.actual is not None:
                    aw, ah = app.actual[2] - app.actual[0], app.actual[3] - app.actual[1]
                    pw, ph = app_panel[2] - app_panel[0], app_panel[3] - app_panel[1]
                    if aw > pw + 2 or ah > ph + 2:
                        need = app_scale * max(aw / pw, ah / ph) * 1.004
                        fit = min((sw - 16) / frame.shape[1], (sh - 72) / frame.shape[0])
                        if need <= fit:
                            log.info("AR app: %s needs %dx%d, enlarging the view x%.2f -> x%.2f", app.label, aw, ah, app_scale, need)
                            app_scale = need; app_geom = None; app_panel = None
                            cv2.moveWindow(WINDOW, max(0, (sw - int(frame.shape[1] * app_scale)) // 2 - 8), 0)
                        elif not app_fit_warned:
                            app_fit_warned = True
                            log.warning("AR app: %s needs %dx%d, more than the screen allows; clicks may be off", app.label, aw, ah)
                W, H = int(frame.shape[1] * app_scale), int(frame.shape[0] * app_scale)
                if now - app_t > 0.3 or app_geom is None:
                    app_t = now; geo = ar_app.image_rect_on_screen(WINDOW)
                    if geo and abs(geo[1][0] - W) <= 2 and abs(geo[1][1] - H) <= 2 and (geo[0], geo[1]) != app_geom:
                        if app_geom is None: ar_app.set_click_through(geo[2], True)
                        app_geom = (geo[0], geo[1])
                        app_panel = ar_app.panel_screen_rect(geo[0], geo[1])
                        app_air.set_region(ar_app.mapping_region(geo[0], geo[1], (sw, sh)))
                        app.place(app_panel); log.info("AR app panel at %s", app_panel)
                disp = cv2.resize(frame, (W, H), interpolation=cv2.INTER_LINEAR)
                px0, py0, px1, py1 = (int(ar_app.PANEL[0] * W), int(ar_app.PANEL[1] * H),
                                      int(ar_app.PANEL[2] * W), int(ar_app.PANEL[3] * H))
                img = app.image
                if img is not None:
                    if img.shape[1] != px1 - px0 or img.shape[0] != py1 - py0:
                        img = cv2.resize(img, (px1 - px0, py1 - py0), interpolation=cv2.INTER_AREA)
                    _paste_rounded(disp[py0:py1, px0:px1], img, 16)   # rounded window corners
                else:
                    disp[py0:py1, px0:px1] = (disp[py0:py1, px0:px1] * 0.35).astype(np.uint8)
                    msg = f"Opening {app.label}..." if app.state == "starting" else f"{app.label}: {app.state}"
                    cv2.putText(disp, msg, (px0 + 30, (py0 + py1) // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
                _rounded_border(disp, (px0 - 2, py0 - 2, px1 + 1, py1 + 1), 18, (235, 235, 235), 2, cv2)
                if mp_lm is not None:   # your hand over the app (half-transparent so the app stays readable)
                    hand_layer = disp.copy(); hands.draw(hand_layer, mp_lm)
                    cv2.addWeighted(hand_layer, 0.55, disp, 0.45, 0, disp)
                if air_out is not None and air_out.anchor is not None:
                    c = (int(air_out.anchor[0] * W), int(air_out.anchor[1] * H))
                    cv2.circle(disp, c, 7 if air_out.button_down else 9, (0, 0, 255) if air_out.button_down else (0, 255, 0),
                               -1 if air_out.button_down else 2, cv2.LINE_AA)
                ar.render(disp, now)
                cv2.putText(disp, f"{app.label}  (AR)", (px0, int(0.06 * H)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(disp, ar.hint, (px0, int(0.105 * H)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 230, 180), 1, cv2.LINE_AA)
                if not sm.can_act:
                    cv2.putText(disp, f"CONTROL OFF ({sm.state.value}) - {toggle_hint(toggle_g)}", (px0 + 330, int(0.06 * H)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2, cv2.LINE_AA)
                if app_dwell.progress > 0 and app_dwell.anchor is not None and app_geom is not None:
                    # hold-to-click ring at the cursor (the display is 1:1 with the screen)
                    cx, cy = int(app_dwell.anchor[0] - app_geom[0][0]), int(app_dwell.anchor[1] - app_geom[0][1])
                    cv2.circle(disp, (cx, cy), 16, (40, 40, 40), 2, cv2.LINE_AA)
                    cv2.ellipse(disp, (cx, cy), (16, 16), -90, 0, int(360 * app_dwell.progress), (0, 255, 255), 4, cv2.LINE_AA)
                app_display = disp

            # ---------------- HUD
            if not gate_res.enabled: hud_reason = f"{gate_res.reason} - centre your face (f = face gate off)"
            elif sm.state != State.CONTROL_ACTIVE: hud_reason = f"FACE OK - {toggle_hint(toggle_g).upper()} TO ENABLE CONTROL"
            else: hud_reason = ""
            hold_pct = int(min(1.0, (now - palm_since) / max(0.1, palm_hold.hold_seconds)) * 100) if palm_since else 0
            if practice:
                extra = ["PRACTICE MODE - ACTIONS OFF (c to exit, Enter saves calibration)",
                         f"Face area {gate_res.area_ratio:.3f} (min {gate.min_face_area_ratio})  Pinch ratio {pinch_now:.2f} (thr {g_cfg['pinch_threshold']})",
                         f"Gesture: {gesture.value}   Toggle hold: {hold_pct}%", calib.summary()]
            else:
                extra = []
                if air_on:
                    mode = "DRAW (b)" if air.mode == "draw" else "MOUSE"
                    extra.append(f"AIR {mode}: {air_out.status if air_out else 'waiting for control/hand'}"
                                 + ("  [physical mouse - yielding]" if driver.overridden else "")
                                 + ("  [clicks off over this window]" if target and is_visual_agent(target.hovered) else ""))
                    if air.mode == "mouse":
                        extra.append(("TRACKPAD (t): fist = lift" if air.motion == "relative" else "BOX MODE (t)")
                                     + f"  | pinch {pinch_now:.2f} / thr {air.left.threshold:.2f}"
                                     + (" learned" if adapt.learned else ""))
                        extra.append("pinch=click/drag  thumb+middle=right  V=scroll")
                    elif air.draw_pen == "pinch": extra.append("pinch = draw   open fingers = stop (move without drawing)")
                    else: extra.append("index only = draw   two fingers / open hand = move without drawing")
                if target:
                    fk = target.focused + "  <-- keys ignored here" if is_visual_agent(target.focused) else target.focused
                    extra += [f"Keys -> {fk or '?'}", f"Scroll -> {target.hovered or '?'}"]
                if palm_since: extra.append(f"Toggle hold: {hold_pct}%")
                if recorder.active: extra.append(f"REC landmarks: {recorder.frames} frames (r to stop)")
                if gate_res.reason.startswith("FACE H"): extra.append(gate_res.reason)
                if camera.reconnects: extra.append(f"camera auto-reconnected {camera.reconnects}x")
                if ar.active: extra = [ar.hint, "desktop control paused while the AR panel is open"]
            hud_debug = debug and not ar.active   # keep the sheet / menu uncluttered
            draw_hud(frame, sm.state, gesture, fps, scroll_units, boxes if hud_debug else None, hud_debug, hud_reason, extra)
            if air_on and not ar_capture:
                draw_air_overlay(frame, None if (air.mode == "mouse" and air.motion == "relative") else air.region, air_out.anchor if air_out else None,
                                 bool(air_out and air_out.button_down), air.mode)
            ar.render(frame, now)
            if debug and mp_lm is not None: hands.draw(frame, mp_lm)
            cv2.imshow(WINDOW, app_display if app is not None and app_display is not None else frame)
            overlay.update(*status_text(sm.state.value, gate_res.reason if not gate_res.enabled else "", air_on, air.mode,
                                        air.motion, air_out.status if air_out else "", True, toggle_hint(toggle_g)))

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
                auto_switched = False; manual_lock = target.focused_process if target else None
                log.info("Air mouse mode -> %s", air.mode)
            if key == ord("t"):
                air.set_motion("absolute" if air.motion == "relative" else "relative"); driver.release()
                log.info("Air mouse motion -> %s", air.motion)
            if key == ord("f"):
                gate.enabled = not gate.enabled; gate.reset(); log.info("Face gate %s", "on" if gate.enabled else "off")
            if key == ord("o"): subprocess.Popen([sys.executable, "-m", "visual_agent.settings_ui"])
            if key == ord("a"):
                ar.set_enabled(not ar.enabled); log.info("AR panel %s", "on" if ar.enabled else "off")
            if key == ord("s"): log.info("Status pill %s", "shown" if overlay.toggle() else "hidden")
            if key == ord("r"):
                if recorder.active: recorder.stop(); log.info("Recording saved: %s (%d frames)", recorder.path, recorder.frames)
                else: log.info("Recording landmarks to %s", recorder.start())
            if key == 13 and practice:
                rec = calib.recommendations()
                if "min_face_area_ratio" in rec:
                    cfg["face_gate"]["min_face_area_ratio"] = rec["min_face_area_ratio"]; gate.min_face_area_ratio = rec["min_face_area_ratio"]
                if "pinch_threshold" in rec:
                    g_cfg["pinch_threshold"] = rec["pinch_threshold"]; pinch_thr = rec["pinch_threshold"]
                    adapt.threshold = rec["pinch_threshold"]; adapt.release = rec["pinch_threshold"] * adapt.release_factor
                    air.set_pinch_threshold(adapt.threshold, adapt.release)
                if rec: save_config(cfg, args.config); log.info("Calibration saved: %s", rec)
            if not sm.can_act: driver.release()
    except KeyboardInterrupt:
        pass
    finally:
        if app is not None: end_app("quit")
        if catalog is not None: catalog.stop()
        driver.stop(); camera.release(); face.close(); hands.close(); overlay.stop(); recorder.stop()
        if adaptive: save_pinch_profile(adapt, log)
        try: cv2.destroyAllWindows()
        except Exception: pass
        if listener: listener.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
