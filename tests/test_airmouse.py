import numpy as np
from visual_agent.airmouse import AirMouseController, region_from_size
from visual_agent.gestures import AdaptivePinchThreshold, Gesture, PinchDetector, classify_hand, index_curled, pinch_ratio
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
    c=AirMouseController(1000, 1000, region=(0.25,0.25,0.75,0.75), motion="absolute")
    out,t=run(c,[hand(0.5,0.5)]*20)
    assert out.status=="MOVE" and not out.button_down and abs(out.target[0]-500)<40
    aim=out.target
    # pinch: thumb jumps to index tip, palm stays -> button down, cursor pinned at aim
    out,t=run(c,[hand(0.5,0.5,pinch=True)]*3, t)
    assert out.button_down and out.target==aim
    out,t=run(c,[hand(0.5,0.5)]*3, t)
    assert not out.button_down

def test_pinch_and_move_drags():
    c=AirMouseController(1000, 1000, region=(0.25,0.25,0.75,0.75), motion="absolute")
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
    c=AirMouseController(1000, 1000, region=(0.25,0.25,0.75,0.75), mode="draw", draw_pen="point")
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


# ---------------- trackpad (relative) mode
def track(c, xs, t0=0.0, gesture=Gesture.NONE, pinch=False, fps=30):
    out=None
    for i,x in enumerate(xs): out=c.update(hand(x,0.5,pinch=pinch), None, gesture, None, t0+i/fps)
    return out, t0+len(xs)/fps

def test_trackpad_still_hand_keeps_cursor_still():
    c=AirMouseController(1920,1080); c.sync_cursor((800,500))
    rng=np.random.default_rng(0)
    out,_=track(c,[0.5+rng.normal(0,0.001) for _ in range(60)])
    assert abs(out.target[0]-800)<=6 and out.status=="MOVE"

def test_trackpad_acceleration_fast_goes_farther_than_slow():
    def travel(frames):
        c=AirMouseController(1920,1080); c.sync_cursor((400,500))
        track(c,[0.4]*15)
        out,_=track(c,[0.4+0.08*min(1,i/frames) for i in range(30)], 0.5)
        return out.target[0]-400
    slow, fast = travel(20), travel(4)       # same 8% hand travel, 0.66 s vs 0.13 s
    assert slow > 60 and fast > 2*slow

def test_trackpad_fist_lifts_and_hand_loss_resyncs():
    c=AirMouseController(1920,1080); c.sync_cursor((900,500))
    track(c,[0.5]*10)
    out,t=track(c,[0.5-0.01*i for i in range(15)], 1.0, gesture=Gesture.FIST)
    assert abs(out.target[0]-900)<=2 and out.status.startswith("LIFTED")
    c.lost(); assert c.needs_sync
    c.sync_cursor((300,300)); out,_=track(c,[0.2]*5, 3.0)
    assert abs(out.target[0]-300)<=2              # continues from the real cursor, no jump

def test_trackpad_click_stays_put_and_edges_do_not_stick():
    c=AirMouseController(1920,1080); c.sync_cursor((1000,500))
    track(c,[0.5]*10)
    out,t=track(c,[0.5]*3, 1.0, pinch=True)
    assert out.button_down and abs(out.target[0]-1000)<=2
    track(c,[0.5]*3, t)                           # release
    c2=AirMouseController(1920,1080); c2.sync_cursor((1900,500))
    track(c2,[0.5]*5); out,t=track(c2,[0.5+0.02*i for i in range(10)], 0.5)
    assert out.target[0]==1918                    # pinned at the edge...
    out,_=track(c2,[0.7-0.02*i for i in range(10)], t)
    assert out.target[0] < 1800                   # ...but moving back responds immediately

# ---------------- adaptive pinch threshold
def test_adaptive_threshold_learns_between_users_clusters():
    a=AdaptivePinchThreshold(initial=0.28, lo=0.22, hi=0.38, update_every=5, max_step=0.01)
    rng=np.random.default_rng(1)
    for _ in range(40):                           # this user's pinches ~0.30, open hand ~0.45+
        for _ in range(10): a.observe(rng.normal(0.30,0.02), True)
        for _ in range(40): a.observe(rng.normal(0.55,0.06), False)
    assert a.learned and 0.32 < a.threshold < 0.40
    assert a.release < a.open_level               # opening the hand always ends a drag

def test_adaptive_threshold_ignores_unseparated_data_and_stays_bounded():
    a=AdaptivePinchThreshold(initial=0.28, update_every=5)
    for i in range(600): a.observe(0.30+0.001*(i%5), i%5==0)   # pinched == open: no signal
    assert a.threshold==0.28 and not a.learned
    b=AdaptivePinchThreshold(initial=0.28, lo=0.22, hi=0.38, update_every=1, max_step=0.01)
    for _ in range(3000): b.observe(0.05, True); b.observe(0.9, False)
    assert b.threshold<=0.38
    first=AdaptivePinchThreshold(initial=0.28, update_every=1, max_step=0.01)
    for _ in range(200): first.observe(0.10, True)
    for _ in range(200): first.observe(0.90, False)
    assert first.threshold<=0.38

def test_adaptive_profile_roundtrip_and_clean_samples():
    a=AdaptivePinchThreshold(initial=0.28); a.load({"threshold":0.31,"release":0.40})
    assert a.threshold==0.31 and a.release==0.40
    a.load({"threshold":0.99}); assert a.threshold==a.hi
    c=AirMouseController(1000,1000)
    run(c,[hand()]*5)
    fist=hand(pinch=True, curl_index=True); fist[4]=fist[8]+[0.005,0,0]
    assert c.update(fist, None, Gesture.FIST, None, 1.0).pinch_sample is None
    assert c.update(hand(), None, Gesture.NONE, None, 1.1).pinch_sample is not None


def _pinch_hand(ratio_open, x=0.5, y=0.5):
    """Hand whose thumb-index gap is small (pinched) or wide (open); middle/ring/pinky curled."""
    pts=np.zeros((21,3)); pts[:,0]=x; pts[:,1]=y+0.05
    pts[0]=[x,y+0.15,0]; pts[9]=[x,y,0]                 # hand size (wrist -> middle knuckle) = 0.15
    pts[6]=[x+0.02,y-0.05,0]; pts[8]=[x+0.03,y-0.10,0]  # index extended
    gap=0.15*ratio_open; pts[4]=[pts[8][0]-gap,pts[8][1],0]; pts[3]=[x-0.03,y,0]
    return pts


def test_draw_mode_pinch_pen_down_and_open_lifts():
    c=AirMouseController(1000, 1000, region=(0.25,0.25,0.75,0.75), mode="draw")
    assert c.draw_pen == "pinch"
    states=[c.update(_pinch_hand(0.10),None,Gesture.PINCH,Gesture.PINCH,i/30).button_down for i in range(6)]
    assert states[-1] and not states[0]                   # needs 2 frames: no 1-frame blips
    wobble=[c.update(_pinch_hand(r),None,Gesture.PINCH,Gesture.PINCH,(6+i)/30).button_down
            for i,r in enumerate([0.33,0.38,0.31,0.36]*3)]
    assert all(wobble)                                     # drifting under 1.5x threshold keeps the stroke
    ups=[c.update(_pinch_hand(0.80),None,Gesture.INDEX_ONLY,Gesture.INDEX_ONLY,(20+i)/30).button_down for i in range(4)]
    assert not ups[-1]                                     # open fingers = pen up, even while pointing


def test_draw_mode_pinch_ignores_fist():
    c=AirMouseController(1000, 1000, region=(0.25,0.25,0.75,0.75), mode="draw")
    assert not any(c.update(_pinch_hand(0.10),None,Gesture.FIST,Gesture.FIST,i/30).button_down for i in range(8))
