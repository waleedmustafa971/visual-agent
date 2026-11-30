import numpy as np, pytest
from visual_agent.gestures import Gesture, HoldDetector, ScrollCalculator, SwipeDetector, classify_hand, finger_states, pinch_distance, pinch_ratio
from visual_agent.smoothing import EMA, GestureDebouncer

def make_hand(extended=()):
    # wrist at origin-ish; extended fingers point up (tip farther from wrist than pip)
    pts=np.tile(np.array([0.5,0.8,0.0]),(21,1))
    fingers={"thumb":(4,3),"index":(8,6),"middle":(12,10),"ring":(16,14),"pinky":(20,18)}
    for i,name in enumerate(fingers):
        tip,pip=fingers[name]; x=0.3+0.1*i
        pts[pip]=[x,0.55,0.0]
        pts[tip]=[x,0.25,0.0] if name in extended else [x,0.62,0.0]
    return pts

def test_open_palm(): assert classify_hand(make_hand({"thumb","index","middle","ring","pinky"}))==Gesture.OPEN_PALM
def test_fist(): assert classify_hand(make_hand(set()))==Gesture.FIST
def test_index_only(): assert classify_hand(make_hand({"index"}))==Gesture.INDEX_ONLY
def test_index_middle(): assert classify_hand(make_hand({"index","middle"}))==Gesture.INDEX_MIDDLE
def test_pinch():
    pts=make_hand({"index"}); pts[9]=[0.5,0.52,0.0]; pts[4]=pts[8]+[0.01,0.0,0.0]
    assert pinch_ratio(pts) < 0.22 and classify_hand(pts)==Gesture.PINCH
    pts[4]=pts[8]+[0.20,0.0,0.0]
    assert pinch_ratio(pts) > 0.22 and classify_hand(pts)!=Gesture.PINCH
def test_finger_states_shape(): assert set(finger_states(make_hand({"index"})))=={"thumb","index","middle","ring","pinky"}
def test_scroll_deadzone_and_clamp():
    sc=ScrollCalculator(dead_zone=0.05, max_units_per_frame=10, scroll_up_speed=20, scroll_down_speed=20, cooldown_ms=0)
    assert 0 < sc.update(Gesture.INDEX_ONLY, 0.5, now=1.0) <= 10  # held gesture scrolls continuously
    assert 0 < sc.update(Gesture.INDEX_ONLY, 0.1, now=2.0) <= 10
    assert 0 > sc.update(Gesture.INDEX_MIDDLE, 0.1, now=3.0) >= -10
    assert sc.update(Gesture.OPEN_PALM, 0.1, now=4.0)==0
def test_ema_and_debounce():
    ema=EMA(0.5); assert np.allclose(ema.update([0,0]),[0,0]); assert np.allclose(ema.update([2,2]),[1,1])
    d=GestureDebouncer(3)
    assert d.update(Gesture.FIST) is None; d.update(Gesture.FIST); assert d.update(Gesture.FIST)==Gesture.FIST

def test_hold_fires_once_per_hold():
    h=HoldDetector(Gesture.OPEN_PALM, hold_seconds=1.0, cooldown_seconds=0.5)
    assert not h.update(Gesture.OPEN_PALM, now=0.0)
    assert h.update(Gesture.OPEN_PALM, now=1.0)
    assert not h.update(Gesture.OPEN_PALM, now=5.0)   # still holding: must not re-toggle
    assert not h.update(Gesture.FIST, now=5.1)        # gesture change re-arms
    assert not h.update(Gesture.OPEN_PALM, now=5.2)
    assert h.update(Gesture.OPEN_PALM, now=6.3)

def test_three_fingers(): assert classify_hand(make_hand({"index","middle","ring"}))==Gesture.THREE_FINGERS
def test_three_fingers_fast_scroll_down():
    sc=ScrollCalculator(max_units_per_frame=40, scroll_up_speed=18, scroll_down_speed=18, cooldown_ms=0)
    assert sc.update(Gesture.THREE_FINGERS, 0.5, now=1.0) < -1
def test_thumb_up_down():
    pts=make_hand({"thumb"}); pts[3]=[0.35,0.55,0.0]; pts[4]=[0.30,0.30,0.0]
    assert classify_hand(pts)==Gesture.THUMB_UP
    pts[3]=[0.42,0.88,0.0]; pts[4]=[0.30,1.05,0.0]; assert classify_hand(pts)==Gesture.THUMB_DOWN
def test_swipe_detector():
    d=SwipeDetector(min_distance=0.2, cooldown_seconds=1.0)
    assert d.update([0.5,0.8], now=0.0) is None; d.update([0.5,0.6], now=0.1)
    assert d.update([0.5,0.4], now=0.2)==Gesture.SWIPE_UP
    assert d.update([0.5,0.9], now=0.3) is None  # cooldown
    d2=SwipeDetector(min_distance=0.2)
    d2.update([0.2,0.5], now=0.0); d2.update([0.4,0.5], now=0.1)
    assert d2.update([0.6,0.5], now=0.2)==Gesture.SWIPE_RIGHT

def test_hold_flicker_does_not_rearm():
    h=HoldDetector(Gesture.OPEN_PALM, hold_seconds=1.0, cooldown_seconds=0.0, release_seconds=0.6)
    h.update(Gesture.OPEN_PALM, now=0.0); assert h.update(Gesture.OPEN_PALM, now=1.0)
    h.update(Gesture.NONE, now=1.1)                    # 0.1s flicker away...
    assert not h.update(Gesture.OPEN_PALM, now=1.2)
    assert not h.update(Gesture.OPEN_PALM, now=3.0)    # ...must not re-fire
    h.update(Gesture.NONE, now=3.1); h.update(Gesture.NONE, now=3.8)  # sustained release re-arms
    assert not h.update(Gesture.OPEN_PALM, now=3.9)
    assert h.update(Gesture.OPEN_PALM, now=5.0)
