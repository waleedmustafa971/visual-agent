import numpy as np
from visual_agent.airmouse import AirMouseController, region_from_size
from visual_agent.gestures import Gesture, PinchDetector, classify_hand, index_curled, pinch_ratio
from visual_agent.smoothing import OneEuroFilter

def hand(cx=0.5, cy=0.5, pinch=False, middle_pinch=False, curl_index=False):
    """Synthetic upright hand centred at (cx, cy). Index extended unless curled."""
    pts=np.zeros((21,3))
    pts[0]=[cx, cy+0.15, 0]                                   # wrist
    for i,(k,x) in enumerate(zip((5,9,13,17),(-0.04,-0.013,0.013,0.04))): pts[k]=[cx+x, cy, 0]  # knuckles
    pts[6]=[cx-0.04, cy-0.06, 0]; pts[8]=[cx-0.04, cy-0.14, 0]  # index pip / tip (extended)
    if curl_index: pts[8]=[cx-0.04, cy+0.02, 0]
    pts[10]=[cx-0.013, cy-0.03, 0]; pts[12]=[cx-0.013, cy+0.02, 0]
    pts[14]=[cx+0.013, cy-0.03, 0]; pts[16]=[cx+0.013, cy+0.02, 0]
    pts[18]=[cx+0.04, cy-0.03, 0];  pts[20]=[cx+0.04, cy+0.02, 0]
    pts[3]=[cx-0.08, cy+0.05, 0]; pts[4]=[cx-0.12, cy, 0]      # thumb out
    if pinch: pts[4]=pts[8]+[0.005,0,0]
    if middle_pinch: pts[12]=[cx-0.013, cy-0.10, 0]; pts[4]=pts[12]+[0.005,0,0]
    return pts

def test_one_euro_smooths_jitter_but_follows_motion():
    f=OneEuroFilter(min_cutoff=1.0, beta=0.01); rng=np.random.default_rng(0)
    vals=[f.update([500+rng.normal(0,4)], t=i/30)[0] for i in range(60)]
    assert np.std(vals[20:]) < 2.0                 # jitter reduced
    for i in range(60,90): out=f.update([500+(i-60)*40], t=i/30)[0]
    assert out > 500+29*40-200                     # fast move: lag stays small

def test_pinch_detector_hysteresis():
    d=PinchDetector(threshold=0.3, release_factor=1.4, confirm_frames=2)
    assert not d.update(0.2); assert d.update(0.2)          # 2 frames to engage
    assert d.update(0.35) and d.update(0.38)                # between thresholds: stays down
    d.update(0.5); assert not d.update(0.5)                 # clearly open: releases
    d.update(0.1); d.update(0.1); assert not d.update(None) # hand lost: immediate release

def test_fist_not_pinch_and_world_landmarks_used():
    fist=hand(pinch=True, curl_index=True); fist[4]=fist[8]+[0.005,0,0]
    assert index_curled(fist) and classify_hand(fist, 0.3)!=Gesture.PINCH
    img=hand(); world=hand(pinch=True)
    assert classify_hand(img, 0.3, world=world)==Gesture.PINCH
    assert pinch_ratio(hand(middle_pinch=True), 12) < 0.1

def test_region_from_size_clamps():
    x0,y0,x1,y1=region_from_size(0.5,0.4,(0.9,0.5))
    assert abs((x1-x0)-0.5)<1e-9 and x1<=1.0 and abs((y1-y0)-0.4)<1e-9

def run(ctrl, frames, t0=0.0, gesture=Gesture.NONE):
    out=None
    for i,f in enumerate(frames): out=ctrl.update(f, None, gesture, None, t0+i/30)
    return out, t0+len(frames)/30

def test_mouse_mode_moves_and_click_lands_where_aimed():
    c=AirMouseController(1000, 1000, region=(0.25,0.25,0.75,0.75))
    out,t=run(c,[hand(0.5,0.5)]*20)
    assert out.status=="MOVE" and not out.button_down and abs(out.target[0]-500)<40
    aim=out.target
    # pinch: thumb jumps to index tip, palm stays -> button down, cursor pinned at aim
    out,t=run(c,[hand(0.5,0.5,pinch=True)]*3, t)
    assert out.button_down and out.target==aim
    out,t=run(c,[hand(0.5,0.5)]*3, t)
    assert not out.button_down

def test_pinch_and_move_drags():
    c=AirMouseController(1000, 1000, region=(0.25,0.25,0.75,0.75))
    out,t=run(c,[hand(0.4,0.5)]*20); start=out.target
    out,t=run(c,[hand(0.4,0.5,pinch=True)]*3, t); assert out.button_down
    out,t=run(c,[hand(0.4+0.01*i,0.5,pinch=True) for i in range(20)], t)
    assert out.button_down and out.status.startswith("DRAG") and out.target[0] > start[0]+150

def test_right_click_and_scroll_and_hand_lost():
    c=AirMouseController(1000, 1000, region=(0.25,0.25,0.75,0.75))
    run(c,[hand()]*10)
    outs=[c.update(hand(middle_pinch=True), None, Gesture.NONE, None, 1+i/30) for i in range(4)]
    assert sum(o.right_click for o in outs)==1 and not any(o.button_down for o in outs)
    c2=AirMouseController(1000, 1000, region=(0.25,0.25,0.75,0.75), scroll_step=0.03)
    run(c2,[hand(0.5,0.6)]*10)
    total=0; tgt=set()
    for i in range(12):
        o=c2.update(hand(0.5,0.6-0.01*i), None, Gesture.INDEX_MIDDLE, None, 1+i/30); total+=o.scroll; tgt.add(o.target)
    assert total>=3 and len(tgt)==1                 # hand up -> scroll up, cursor frozen
    lost=c2.lost(); assert lost.target is None and not lost.button_down

def test_draw_mode_pen_follows_index_pose():
    c=AirMouseController(1000, 1000, region=(0.25,0.25,0.75,0.75), mode="draw")
    o=None
    for i in range(3): o=c.update(hand(), None, Gesture.INDEX_ONLY, Gesture.INDEX_ONLY, i/30)
    assert o.button_down and o.status.startswith("DRAW: PEN DOWN")
    o=c.update(hand(), None, Gesture.INDEX_ONLY, Gesture.NONE, 0.2)      # ambiguous frame: stroke continues
    assert o.button_down
    for i in range(3): o=c.update(hand(), None, Gesture.INDEX_MIDDLE, Gesture.INDEX_MIDDLE, 0.3+i/30)
    assert not o.button_down

def test_press_registers_on_first_pinched_frame():
    d=PinchDetector(threshold=0.34, release_factor=1.3, confirm_frames=2, press_frames=1)
    assert d.update(0.25)                                    # click on time: no extra frame
    assert d.update(0.40)                                    # inside hysteresis band: held
    d.update(0.5); assert not d.update(0.5)                  # release still needs 2 frames
    c=AirMouseController(1000, 1000)
    run(c,[hand()]*10)
    assert c.update(hand(pinch=True), None, Gesture.NONE, None, 1.0).button_down
