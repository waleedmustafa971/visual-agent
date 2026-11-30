"""Local visual agent entry point. No cloud, no API key required.

Keys: q/Esc quit, d toggle debug landmarks, p pause/resume.
Global pause hotkey (config safety.pause_hotkey, default Ctrl+Alt+Esc) is
handled via optional pynput if installed; otherwise use p / failsafe.
"""
from __future__ import annotations
import argparse, logging, subprocess, sys, time
from pathlib import Path
from visual_agent.actions import ActionExecutor
from visual_agent.camera import Camera, CameraError
from visual_agent.airmouse import AirMouseMapper
from visual_agent.calibration import CalibrationTracker
from visual_agent.config import load_config, save_config
from visual_agent.target_window import get_target_info, is_visual_agent
from visual_agent.face_gate import FaceGate, FaceDetector
from visual_agent.gestures import Gesture, ScrollCalculator, SwipeDetector, classify_hand, pinch_ratio
from visual_agent.hand_tracker import HandTracker
from visual_agent.logging_utils import setup_logging
from visual_agent.smoothing import EMA, GestureDebouncer
from visual_agent.state_machine import State, VisualAgentStateMachine
from visual_agent.ui import draw_hud

def main() -> int:
    ap=argparse.ArgumentParser(description="Local visual agent (webcam gestures)")
    ap.add_argument("--config", default="config.yaml"); ap.add_argument("--camera", type=int, default=None)
    args=ap.parse_args()
    cfg=load_config(args.config)
    log=setup_logging(cfg["logging"].get("level","INFO"), cfg["logging"].get("log_file"))
    log.info("Starting visual agent locally (no frames leave this device)")
    sm=VisualAgentStateMachine()
    gate_cfg=cfg["face_gate"]
    gate=FaceGate(gate_cfg["min_face_area_ratio"], gate_cfg["center_tolerance"], gate_cfg["stable_seconds"], gate_cfg["enabled"], grace_seconds=1.5)
    actions=ActionExecutor(cfg["actions"]["enable_scroll"], cfg["actions"]["enable_click"], cfg["actions"]["enable_app_launcher"],
                           cfg["gestures"]["cooldown_ms"], cfg["safety"].get("failsafe",True), on_failsafe=lambda: sm.pause(),
                           scroll_cooldown_ms=cfg["scroll"].get("scroll_cooldown_ms",80))
    scroll_cfg=cfg["scroll"]
    scroller=ScrollCalculator(scroll_cfg.get("scroll_dead_zone", scroll_cfg.get("dead_zone",0.02)),
        scroll_cfg["max_units_per_frame"], scroll_cfg["smoothing_alpha"],
        scroll_cfg.get("scroll_up_speed",12), scroll_cfg.get("scroll_down_speed",12),
        scroll_cfg.get("scroll_cooldown_ms", scroll_cfg.get("cooldown_ms",50)))
    debouncer=GestureDebouncer(cfg["gestures"]["gesture_stable_frames"])
    center_smoother=EMA(scroll_cfg["smoothing_alpha"])
    from visual_agent.gestures import HoldDetector
    palm_hold=HoldDetector(Gesture.OPEN_PALM, cfg["gestures"]["open_palm_hold_seconds"], cooldown_seconds=3.0, release_seconds=0.6)
    fist_hold=HoldDetector(Gesture.FIST, cfg["gestures"]["fist_hold_seconds"], cooldown_seconds=3.0, release_seconds=0.6)
    pinch_last=0.0; pinch_armed=True; pinch_release_since=None; swipe=SwipeDetector(); thumb_last=0.0
    # Optional global hotkey via pynput (only if installed)
    listener=None
    try:
        from pynput import keyboard
        combo={keyboard.Key.ctrl_l, keyboard.Key.ctrl_r, keyboard.Key.alt_l, keyboard.Key.alt_r, keyboard.Key.esc}
        pressed=set()
        def _press(k):
            pressed.add(k)
            if keyboard.Key.esc in pressed and any(k in pressed for k in (keyboard.Key.ctrl_l,keyboard.Key.ctrl_r)) and any(k in pressed for k in (keyboard.Key.alt_l,keyboard.Key.alt_r)):
                log.info("Pause hotkey pressed"); sm.pause(manual=True)
        def _rel(k): pressed.discard(k)
        listener=keyboard.Listener(on_press=_press, on_release=_rel); listener.start()
    except Exception:
        log.info("pynput not installed; global hotkey unavailable (use p key / mouse-to-corner failsafe)")
    cam_index = cfg["camera"]["index"] if args.camera is None else args.camera
    try:
        import cv2
        camera=Camera(cam_index, cfg["camera"]["width"], cfg["camera"]["height"], cfg["camera"]["mirror"]).open()
        face=FaceDetector(min_detection_confidence=0.6); hands=HandTracker(cfg["hand"]["max_hands"], cfg["hand"]["min_detection_confidence"], cfg["hand"]["min_tracking_confidence"])
        log.info("Detector backends: face=%s hand=%s", getattr(face,"backend","?"), getattr(hands,"backend","?"))
    except (CameraError, RuntimeError, ImportError) as e:
        sm.set_error(); log.error("%s", e); return 1
    debug=True; fps=0.0; prev_t=time.monotonic(); prev_center_y=None
    tele_t=time.monotonic(); tele_scroll_calls=0; tele_scroll_units=0; tele_frames=0; tele_keys=0; tele_clicks=0
    last_hand_seen=0.0; last_raw=Gesture.NONE; current_raw=Gesture.NONE
    practice=False; calib=CalibrationTracker(); palm_since=None
    air_cfg=cfg.get("air_mouse",{}); air_on=bool(air_cfg.get("enabled", False))
    sw,sh=actions.screen_size(); mapper=AirMouseMapper(sw, sh, air_cfg.get("margin",0.15), air_cfg.get("dead_zone_px",4))
    tip_smoother=EMA(scroll_cfg["smoothing_alpha"]); proc_w=512
    target=None; target_t=0.0; tray_paused=False; pinch_now=0.0; frame_idx=0; cached_boxes=[]
    try:
        while True:
            frame=camera.read()
            if frame is None: sm.set_error(); log.error("Failed to read camera frame"); break
            now=time.monotonic(); dt=max(1e-6, now-prev_t); fps=0.9*fps+0.1*(1/dt); prev_t=now
            proc=frame
            if frame.shape[1]>proc_w:
                proc=cv2.resize(frame, (proc_w, int(frame.shape[0]*proc_w/frame.shape[1])), interpolation=cv2.INTER_AREA)
            frame_idx+=1
            if frame_idx%3==1 or not gate_cfg["enabled"]:
                cached_boxes=face.detect(proc) if gate_cfg["enabled"] else [(0.3,0.2,0.4,0.5)]
            boxes=cached_boxes  # face moves slowly; detecting every 3rd frame triples headroom
            gate_res=gate.evaluate(boxes, now)
            if gate_res.enabled and not sm.manual_pause: sm.on_face_stable(now)
            elif not gate_res.enabled: sm.on_face_lost(now)
            landmarks, mp_lm = hands.process(proc)
            if landmarks:
                last_hand_seen=now; current_raw=classify_hand(landmarks, cfg["gestures"]["pinch_threshold"]); last_raw=current_raw
                pinch_now=pinch_ratio(landmarks)
                if practice: calib.add_pinch(pinch_now)
            if practice: calib.add_face(gate_res.area_ratio)
            raw=last_raw if (landmarks or now-last_hand_seen<0.3) else Gesture.NONE
            gesture=debouncer.update(raw) or Gesture.NONE
            act = sm.can_act and not practice
            if gesture==Gesture.OPEN_PALM:
                if palm_since is None: palm_since=now
            else: palm_since=None
            scroll_units=0
            if landmarks:
                feats=hands.features(landmarks)
                smoothed=center_smoother.update(feats.center)
                if palm_hold.update(gesture, now) and gate_res.enabled:
                    sm.toggle_control(); log.info("Control toggled -> %s", sm.state.value)
                if cfg["gestures"].get("enable_fist_emergency", True) and fist_hold.update(gesture, now):
                    sm.pause(); log.warning("Fist hold: emergency pause")
                if gesture==Gesture.PINCH: pinch_release_since=None
                elif pinch_release_since is None: pinch_release_since=now
                elif now-pinch_release_since>0.6: pinch_armed=True
                swipe_gesture = swipe.update(smoothed, now) if (landmarks and current_raw==Gesture.OPEN_PALM and act) else None
                if swipe_gesture and act:
                    key={Gesture.SWIPE_UP:"pageup", Gesture.SWIPE_DOWN:"pagedown",
                         Gesture.SWIPE_LEFT:"browser_back", Gesture.SWIPE_RIGHT:"browser_forward"}.get(swipe_gesture)
                    if key and cfg["actions"].get("enable_page_keys", True):
                        if actions.press_key(key, act): tele_keys+=1
                        log.info("Swipe %s -> %s", swipe_gesture.value, key)
                if act and gesture in (Gesture.THUMB_UP, Gesture.THUMB_DOWN) and now-thumb_last>0.25:
                    if cfg["actions"].get("enable_volume", True):
                        if actions.press_key("volumeup" if gesture==Gesture.THUMB_UP else "volumedown", act): tele_keys+=1
                        thumb_last=now
                if act and air_on and gesture==Gesture.INDEX_ONLY:
                    tip=tip_smoother.update(landmarks[8]); pt=mapper.map(float(tip[0]), float(tip[1]))
                    if pt: actions.move_mouse(pt[0], pt[1], act)
                if act:
                    if not (air_on and gesture==Gesture.INDEX_ONLY):
                        scroll_units=scroller.update(gesture, float(smoothed[1]), now)
                    if scroll_units:
                        if actions.scroll(scroll_units, act): tele_scroll_calls+=1; tele_scroll_units+=scroll_units
                    if gesture==Gesture.PINCH and pinch_armed and now-pinch_last>1.5:
                        if actions.click(act): pinch_last=now; pinch_armed=False; tele_clicks+=1; log.info("Pinch click")
                        elif not cfg["actions"].get("enable_click", False): pinch_armed=False
                    # TWO_FINGER_SWIPE_UP is approximated by INDEX_MIDDLE only when launcher
                    # is explicitly enabled in config; disabled by default (disruptive/OS-specific).
            if not gate_res.enabled: hud_reason=f"{gate_res.reason} / CONTROL PAUSED - centre face, move closer"
            elif sm.state!=State.CONTROL_ACTIVE: hud_reason="FACE OK - HOLD OPEN PALM 1s TO ENABLE CONTROL"
            else: hud_reason=""
            if now-target_t>=0.5:
                target_t=now; target=get_target_info()
                if Path(".agent_quit").exists():
                    Path(".agent_quit").unlink(missing_ok=True); log.info("Quit requested from tray"); break
                pause_flag=Path(".agent_pause").exists()
                if pause_flag and not tray_paused: sm.pause(manual=True); tray_paused=True; log.info("Paused from tray")
                elif not pause_flag and tray_paused:
                    tray_paused=False; sm.manual_pause=False
                    if gate_res.enabled: sm.on_face_stable(now)
            tele_frames+=1
            if now-tele_t>=2.0:
                if fps<18 and proc_w>416: proc_w-=112
                elif fps>27 and proc_w<640: proc_w+=112
                log.info("telemetry state=%s gesture=%s gate=%s scroll_calls=%d scroll_units=%d keys=%d clicks=%d fps=%.0f", sm.state.value, gesture.value, gate_res.reason, tele_scroll_calls, tele_scroll_units, tele_keys, tele_clicks, fps)
                tele_t=now; tele_scroll_calls=0; tele_scroll_units=0; tele_frames=0; tele_keys=0; tele_clicks=0
            hold_pct = int(min(1.0,(now-palm_since)/max(0.1,cfg["gestures"]["open_palm_hold_seconds"]))*100) if palm_since else 0
            if practice:
                extra=[f"PRACTICE MODE - ACTIONS OFF (c to exit, Enter saves calibration)",
                       f"Face area {gate_res.area_ratio:.3f} (min {gate_cfg['min_face_area_ratio']})  Pinch ratio {pinch_now:.2f} (thr {cfg['gestures']['pinch_threshold']})",
                       f"Gesture: {gesture.value}   Palm hold: {hold_pct}%", calib.summary()]
            else:
                extra=[]
                if target:
                    fk = target.focused+"  <-- keys ignored here" if is_visual_agent(target.focused) else target.focused
                    extra=[f"Keys -> {fk or '?'}", f"Scroll -> {target.hovered or '?'}"]
                if air_on: extra.append("AIR MOUSE ON (index moves cursor)")
            draw_hud(frame, sm.state, gesture, fps, scroll_units, boxes if debug else None, debug, hud_reason, extra)
            if debug and mp_lm is not None: hands.draw(frame, mp_lm)
            cv2.imshow("Visual Agent (local)", frame)
            key=cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27): break
            if key==ord("d"): debug=not debug
            if key==ord("p"): sm.toggle_pause(face_stable=gate_res.enabled)
            if key==ord("c"):
                practice=not practice; log.info("Practice mode %s", practice)
                if not practice: log.info("Calibration: %s", calib.summary())
            if key==ord("m"): air_on=not air_on; mapper.reset(); log.info("Air mouse %s", air_on)
            if key==ord("o"): subprocess.Popen([sys.executable,"-m","visual_agent.settings_ui"])
            if key==13 and practice:
                rec=calib.recommendations()
                if "min_face_area_ratio" in rec: cfg["face_gate"]["min_face_area_ratio"]=rec["min_face_area_ratio"]; gate.min_face_area_ratio=rec["min_face_area_ratio"]
                if "pinch_threshold" in rec: cfg["gestures"]["pinch_threshold"]=rec["pinch_threshold"]
                if rec: save_config(cfg, args.config); log.info("Calibration saved: %s", rec)
    except KeyboardInterrupt:
        pass
    finally:
        camera.release(); face.close(); hands.close()
        try:
            import cv2; cv2.destroyAllWindows()
        except Exception: pass
        if listener: listener.stop()
    return 0

if __name__=="__main__":
    raise SystemExit(main())

