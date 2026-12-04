"""Pure gesture classification from 21 MediaPipe hand landmarks."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math, time
import numpy as np

class Gesture(str, Enum):
    NONE="NONE"; OPEN_PALM="OPEN_PALM"; INDEX_ONLY="INDEX_ONLY"
    INDEX_MIDDLE="INDEX_MIDDLE"; PINCH="PINCH"; FIST="FIST"; TWO_FINGER_SWIPE_UP="TWO_FINGER_SWIPE_UP"
    THREE_FINGERS="THREE_FINGERS"; THUMB_UP="THUMB_UP"; THUMB_DOWN="THUMB_DOWN"
    SWIPE_UP="SWIPE_UP"; SWIPE_DOWN="SWIPE_DOWN"; SWIPE_LEFT="SWIPE_LEFT"; SWIPE_RIGHT="SWIPE_RIGHT"

# wrist, thumb, index, middle, ring, pinky (tip, pip/ip)
FINGERS={"thumb":(4,3),"index":(8,6),"middle":(12,10),"ring":(16,14),"pinky":(20,18)}

def _pts(landmarks):
    pts=np.asarray(landmarks,dtype=float)
    if pts.shape not in ((21,2),(21,3)): raise ValueError(f"expected 21 landmarks, got {pts.shape}")
    return pts

def _d(a,b): return float(np.linalg.norm(a-b))

def finger_states(landmarks) -> dict[str,bool]:
    pts=_pts(landmarks); wrist=pts[0]; states={}
    for name,(tip,pip) in FINGERS.items():
        states[name]=_d(pts[tip],wrist) > _d(pts[pip],wrist)*1.08
    return states

def pinch_distance(landmarks) -> float:
    pts=_pts(landmarks); return _d(pts[4],pts[8])

def pinch_ratio(landmarks, finger_tip: int = 8) -> float:
    """Thumb-to-fingertip distance normalised by hand size (wrist -> middle knuckle).

    Scale-invariant: works whether the hand is near or far from the camera.
    Pass MediaPipe *world* landmarks (metric 3D) when available: in 2D image
    coordinates a finger pointed at the camera is foreshortened, so its tip
    looks close to the thumb and ordinary pointing was misread as a pinch.
    finger_tip=8 -> index (left click), 12 -> middle (right click).
    """
    pts=_pts(landmarks); scale=_d(pts[0],pts[9])
    return _d(pts[4],pts[finger_tip])/scale if scale>1e-6 else 1.0

def index_curled(landmarks) -> bool:
    """True when the index tip is folded back toward the palm (fist), so a small
    thumb-index gap in a fist is not mistaken for a pinch."""
    pts=_pts(landmarks); wrist=pts[0]
    return _d(pts[8],wrist) < 0.85*_d(pts[6],wrist)

def palm_center(landmarks):
    """Stable hand point (wrist + knuckles). Unaffected by finger curls or pinching."""
    pts=_pts(landmarks); return pts[[0,5,9,13,17]].mean(axis=0)

def hand_center(landmarks):
    pts=_pts(landmarks); return pts.mean(axis=0)

@dataclass
class HandFeatures:
    fingers: dict; pinch_distance: float; center: object; velocity: object = None

def compute_features(landmarks, prev_center=None, dt: float = 0.0) -> HandFeatures:
    pts=_pts(landmarks); c=hand_center(pts)
    vel=None
    if prev_center is not None and dt>0: vel=(c-np.asarray(prev_center,dtype=float))/dt
    return HandFeatures(finger_states(pts), pinch_distance(pts), c, vel)

def classify_hand(landmarks, pinch_threshold: float = 0.22, world=None) -> Gesture:
    """Classify a hand pose. `world` = optional metric 3D landmarks (preferred for
    finger/pinch geometry; image `landmarks` are still used for thumb up/down)."""
    if landmarks is None: return Gesture.NONE
    pts=_pts(landmarks)
    geo=_pts(world) if world is not None else pts
    if pinch_ratio(geo) < pinch_threshold and not index_curled(geo): return Gesture.PINCH
    s=finger_states(geo)
    ext=[k for k,v in s.items() if v]
    if s["thumb"] and not any(s[k] for k in ("index","middle","ring","pinky")):
        if pts[4][1] < pts[0][1]-0.12: return Gesture.THUMB_UP
        if pts[4][1] > pts[0][1]+0.12: return Gesture.THUMB_DOWN
        return Gesture.NONE
    if s["index"] and s["middle"] and s["ring"] and not s["pinky"]: return Gesture.THREE_FINGERS
    if len(ext)>=4: return Gesture.OPEN_PALM
    if not ext: return Gesture.FIST
    if s["index"] and not any(s[k] for k in ("middle","ring","pinky")): return Gesture.INDEX_ONLY
    if s["index"] and s["middle"] and not s["ring"] and not s["pinky"]: return Gesture.INDEX_MIDDLE
    return Gesture.NONE

class HoldDetector:
    """Fires once when gesture held >= seconds; re-arms after gesture leaves / cooldown."""
    def __init__(self, gesture, hold_seconds=1.0, cooldown_seconds=1.0, release_seconds=0.0):
        self.gesture=gesture; self.hold_seconds=float(hold_seconds); self.cooldown_seconds=float(cooldown_seconds)
        self.release_seconds=float(release_seconds)
        self._since=None; self._last_fired=-1e18; self._spent=False; self._release_since=None
    def update(self, gesture, now=None) -> bool:
        now=time.monotonic() if now is None else now
        if gesture!=self.gesture:
            self._since=None
            if self._spent:
                if self.release_seconds<=0: self._spent=False
                else:
                    if self._release_since is None: self._release_since=now
                    elif now-self._release_since>=self.release_seconds: self._spent=False; self._release_since=None
            return False
        self._release_since=None
        if self._spent: return False  # one fire per hold; flicker back to the gesture does NOT re-arm
        if self._since is None: self._since=now
        if now-self._since>=self.hold_seconds and now-self._last_fired>=self.cooldown_seconds:
            self._last_fired=now; self._spent=True; return True
        return False
    def reset(self): self._since=None; self._spent=False; self._release_since=None

class ScrollCalculator:
    """Position-based proportional scrolling with dead-zone, clamp and cooldown."""
    def __init__(self, dead_zone=0.02, max_units_per_frame=40, smoothing_alpha=0.35,
                 scroll_up_speed=12, scroll_down_speed=12, cooldown_ms=50):
        self.dead_zone=float(dead_zone); self.max_units=int(max_units_per_frame)
        self.up=int(scroll_up_speed); self.down=int(scroll_down_speed); self.cooldown=cooldown_ms/1000.0
        self._last=0.0; self.last_intensity=0.0
    def update(self, gesture, hand_y: float, now=None) -> int:
        now=time.monotonic() if now is None else now
        direction={Gesture.INDEX_ONLY:1, Gesture.INDEX_MIDDLE:-1, Gesture.THREE_FINGERS:-2}.get(gesture,0)
        if direction==0: self.last_intensity=0.0; return 0
        if now-self._last < self.cooldown: return 0
        # Gesture itself is the scroll command: scroll continuously while held.
        # Hand distance from centre (beyond the dead-zone) scales speed 0.6x-1.6x.
        offset=abs(float(hand_y)-0.5)
        intensity=min(1.0,max(0.0,(offset-self.dead_zone)/max(1e-6,(0.5-self.dead_zone))))
        self.last_intensity=intensity
        speed=self.up if direction>0 else self.down
        units=int(round(direction*(speed/10.0)*(0.6+intensity)))  # wheel notches (1 notch = 120 delta)
        units=max(-self.max_units,min(self.max_units,units))
        if units: self._last=now
        return units


class SwipeDetector:
    """Detects fast hand swipes from smoothed centre history (screen coords).

    Feed only with an open palm to avoid conflicting with scroll gestures.
    Fires once, then needs a cooldown; history is cleared on fire.
    """
    def __init__(self, window_seconds=0.6, min_distance=0.15, cooldown_seconds=1.0):
        self.window=float(window_seconds); self.min_distance=float(min_distance); self.cooldown=float(cooldown_seconds)
        self._hist=[]; self._last_fired=-1e18
    def update(self, center, now=None):
        now=time.monotonic() if now is None else now
        c=(float(center[0]), float(center[1])); self._hist.append((now,c))
        self._hist=[h for h in self._hist if now-h[0]<=self.window]
        if now-self._last_fired<self.cooldown or len(self._hist)<3: return None
        (t0,c0)=self._hist[0]; dx,dy=c[0]-c0[0], c[1]-c0[1]
        if max(abs(dx),abs(dy))<self.min_distance: return None
        self._last_fired=now; self._hist.clear()
        if abs(dx)>abs(dy): return Gesture.SWIPE_RIGHT if dx>0 else Gesture.SWIPE_LEFT
        return Gesture.SWIPE_DOWN if dy>0 else Gesture.SWIPE_UP
    def reset(self): self._hist.clear()


class PinchDetector:
    """Pinch state with hysteresis + frame confirmation (no 5-frame debounce lag).

    Engages when ratio < threshold for `confirm_frames` frames, and releases only
    when ratio > threshold*release_factor for `confirm_frames` frames. The gap
    between the two thresholds stops the button chattering when the fingers hover
    near the threshold -- essential for click-and-drag / drawing.
    """
    def __init__(self, threshold: float = 0.30, release_factor: float = 1.4, confirm_frames: int = 2,
                 press_frames: int | None = None):
        self.threshold=float(threshold); self.release_factor=float(release_factor)
        self.confirm=max(1,int(confirm_frames)); self.pinched=False; self._count=0
        self.press_frames=max(1,int(press_frames)) if press_frames is not None else self.confirm
    @property
    def release_threshold(self): return self.threshold*self.release_factor
    def update(self, ratio) -> bool:
        if ratio is None:  # hand lost: release immediately (never leave a button stuck down)
            self.pinched=False; self._count=0; return False
        want = ratio > self.release_threshold if self.pinched else ratio < self.threshold
        self._count = self._count+1 if want else 0
        if self._count>=(self.confirm if self.pinched else self.press_frames): self.pinched=not self.pinched; self._count=0
        return self.pinched
    def reset(self): self.pinched=False; self._count=0
