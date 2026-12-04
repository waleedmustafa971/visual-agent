import numpy as np
from visual_agent.airmouse import AirMouseController
from visual_agent.gestures import Gesture, classify_hand
from visual_agent.status_overlay import status_text
from visual_agent.target_window import TargetInfo, app_matches
from visual_agent import startup

def make_hand(extended=()):
    pts=np.tile(np.array([0.5,0.8,0.0]),(21,1))
    for i,(name,(tip,pip)) in enumerate({"thumb":(4,3),"index":(8,6),"middle":(12,10),"ring":(16,14),"pinky":(20,18)}.items()):
        x=0.3+0.1*i; pts[pip]=[x,0.55,0.0]; pts[tip]=[x,0.25,0.0] if name in extended else [x,0.62,0.0]
    return pts

def test_rock_sign_is_its_own_gesture():
    assert classify_hand(make_hand({"index","pinky"}))==Gesture.ROCK
    assert classify_hand(make_hand({"thumb","index","pinky"}))==Gesture.ROCK
    assert classify_hand(make_hand({"index","middle"}))==Gesture.INDEX_MIDDLE   # scroll gesture unaffected

def _hand_at(cx):
    pts=np.zeros((21,3)); pts[:,0]=cx; pts[:,1]=0.5
    pts[0]=[cx,0.65,0]; pts[8]=[cx-0.04,0.36,0]; pts[6]=[cx-0.04,0.44,0]; pts[4]=[cx-0.12,0.5,0]; pts[12]=[cx,0.52,0]
    return pts

def test_prediction_leads_while_moving_and_settles_at_rest():
    def run(pred):
        c=AirMouseController(1920,1080,motion="absolute",prediction_s=pred); xs=[]
        for i in range(30): xs.append(c.update(_hand_at(0.35+0.006*i),None,Gesture.NONE,None,i/30).target[0])
        moving=xs[-1]
        for i in range(30,60): rest=c.update(_hand_at(0.35+0.006*29),None,Gesture.NONE,None,i/30).target[0]
        return moving, rest
    m0,r0=run(0.0); m1,r1=run(0.03)
    assert m1 > m0 + 5            # aims ahead of the lagging filtered position
    assert abs(r1-r0) <= 2        # no residual offset once the hand stops

def test_prediction_never_applied_while_dragging():
    c=AirMouseController(1920,1080,motion="absolute",prediction_s=0.05)
    for i in range(10): c.update(_hand_at(0.4),None,Gesture.NONE,None,i/30)
    c._lead((100,100), moving=True); assert np.allclose(c._lead((110,100), moving=False), (110,100))

def test_app_matching_prefers_process_names():
    paint=TargetInfo("Untitled - Paint","", "mspaint.exe","Untitled - Paint")
    browser=TargetInfo("How to paint - Chrome","", "chrome.exe","How to paint a wall - Google Chrome")
    excal=TargetInfo("Excalidraw","", "chrome.exe","Excalidraw - Google Chrome")
    procs=["mspaint.exe"]; titles=["excalidraw"]
    assert app_matches(paint,procs,titles) and not app_matches(browser,procs,titles) and app_matches(excal,procs,titles)
    assert not app_matches(None,procs,titles)

def test_status_text_states():
    assert status_text("CONTROL_ACTIVE", air_on=True, motion="relative", air_status="MOVE")==("ON  ·  TRACKPAD  ·  MOVE","on")
    assert status_text("CONTROL_ACTIVE", air_on=True, mode="draw", air_status="DRAW: PEN DOWN (drawing)")[1]=="draw"
    assert status_text("FACE_GATED", toggle_hint="hold ROCK")[0].startswith("OFF")
    assert status_text("PAUSED", gate_reason="FACE NOT DETECTED - centre")[0]=="PAUSED  ·  Face Not Detected"
    assert status_text("CONTROL_ACTIVE", camera_ok=False)[1]=="camera"

def test_startup_enable_disable(tmp_path):
    assert not startup.is_enabled(tmp_path)
    p=startup.enable(tmp_path, project=tmp_path); assert startup.is_enabled(tmp_path) and "run.bat" in p.read_text()
    assert startup.disable(tmp_path) and not startup.is_enabled(tmp_path)
