"""Air mouse: hand -> cursor, with pinch click / drag and a draw (painter) mode.

Pure logic (no OS calls) so it is unit-testable; `mouse_driver.MouseDriver`
turns the output into real cursor movement and button presses.

Mouse mode (default)
  - Cursor follows the *palm centre* (wrist + knuckles). Unlike the fingertip it
    does not move when you pinch, so clicks land where you aimed.
  - Pinch thumb+index  = left button DOWN, open = UP. Quick pinch = click,
    pinch-and-move = drag (select text, move windows, draw in Paint).
  - Pinch thumb+middle = right click.
  - Two fingers up (index+middle, "V") = scroll: cursor freezes, move hand up/down.
  - Fist = hold cursor still (e.g. to rest your arm without moving the pointer).
  - Hand lost = button released immediately (a button can never stay stuck).

Draw mode (for Paint / whiteboards; key `b`)
  - Cursor follows the index fingertip for precision.
  - Index finger only (or pinch) = pen DOWN (left button held) -> draws.
  - Any other pose (two fingers, open palm) = pen UP -> move without drawing.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .gestures import Gesture, PinchDetector, index_curled, palm_center, pinch_ratio
from .smoothing import OneEuroFilter


class AirMouseMapper:
    """Maps a normalised camera point inside an active `region` to screen pixels.

    The region is smaller than the frame on purpose: the whole screen is reachable
    with small hand movements, without pushing the hand to the frame edge where
    tracking gets lost.
    """
    def __init__(self, screen_width=1920, screen_height=1080, margin=0.15, dead_zone_px=4, region=None):
        self.w = int(screen_width); self.h = int(screen_height); self.margin = float(margin); self.dead = float(dead_zone_px)
        m = self.margin
        self.region = tuple(float(v) for v in (region if region is not None else (m, m, 1 - m, 1 - m)))
        self._last = None

    def to_screen(self, x: float, y: float):
        x0, y0, x1, y1 = self.region
        nx = (float(x) - x0) / max(1e-6, x1 - x0); ny = (float(y) - y0) / max(1e-6, y1 - y0)
        px = min(self.w - 2.0, max(2.0, nx * (self.w - 1))); py = min(self.h - 2.0, max(2.0, ny * (self.h - 1)))
        return px, py

    def map(self, x: float, y: float):
        fx, fy = self.to_screen(x, y); px, py = int(fx), int(fy)
        if self._last is not None and abs(px - self._last[0]) < self.dead and abs(py - self._last[1]) < self.dead:
            return None  # inside dead-zone: hold still
        self._last = (px, py); return (px, py)

    def reset(self): self._last = None


def region_from_size(width: float, height: float, center=(0.5, 0.5)):
    """Build (x0, y0, x1, y1) from a size in frame fractions around a centre."""
    w = min(0.95, max(0.15, float(width))); h = min(0.95, max(0.15, float(height)))
    cx = min(1 - w / 2, max(w / 2, float(center[0]))); cy = min(1 - h / 2, max(h / 2, float(center[1])))
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


@dataclass
class AirMouseOutput:
    target: tuple | None = None   # screen pixel to move to; None = leave cursor alone
    button_down: bool = False     # desired left-button state
    right_click: bool = False     # fire one right click this frame
    scroll: int = 0               # wheel notches (+ up / - down)
    status: str = "IDLE"
    anchor: tuple | None = None   # normalised camera point used (for the HUD)
    pinch: float | None = None    # thumb-index ratio (for the HUD)


class AirMouseController:
    MODES = ("mouse", "draw")
    _PEN_DOWN = frozenset({Gesture.INDEX_ONLY, Gesture.PINCH})
    _PEN_UP = frozenset({Gesture.INDEX_MIDDLE, Gesture.OPEN_PALM, Gesture.THREE_FINGERS, Gesture.FIST,
                         Gesture.THUMB_UP, Gesture.THUMB_DOWN})

    def __init__(self, screen_w, screen_h, region=(0.29, 0.32, 0.71, 0.68), min_cutoff=1.2, beta=0.02,
                 pinch_threshold=0.28, click_freeze_s=0.15, release_freeze_s=0.10, drag_start_px=20,
                 scroll_step=0.035, scroll_invert=False, mode="mouse", pen_confirm_frames=2, d_cutoff=2.0,
                 pinch_release_factor=1.3):
        self.mapper = AirMouseMapper(screen_w, screen_h, region=region, dead_zone_px=0)
        self.min_cutoff = float(min_cutoff); self.beta = float(beta)
        self.filter = OneEuroFilter(self.min_cutoff, self.beta, float(d_cutoff))
        # press registers on the first pinched frame (click on time); release needs 2 frames (no chatter)
        self.left = PinchDetector(pinch_threshold, pinch_release_factor, confirm_frames=2, press_frames=1)
        self.right = PinchDetector(pinch_threshold, pinch_release_factor, confirm_frames=2, press_frames=2)
        self.click_freeze_s = float(click_freeze_s); self.release_freeze_s = float(release_freeze_s)
        self.drag_start_px = float(drag_start_px); self.scroll_step = float(scroll_step)
        self.scroll_invert = bool(scroll_invert); self.pen_confirm = max(1, int(pen_confirm_frames))
        self.mode = mode if mode in self.MODES else "mouse"
        self._reset_state()

    # ------------------------------------------------------------------ state
    def _reset_state(self):
        self._hold_pt = None        # cursor pinned here while frozen / scrolling / fist
        self._freeze_until = 0.0
        self._press_raw = None      # raw position at pinch start (drag detection)
        self._offset = np.zeros(2)  # keeps the cursor continuous after a hold ends
        self._last_t = None; self._last_target = None
        self._scroll_ref = None; self._pen = False; self._pen_count = 0
        self.left.reset(); self.right.reset()

    def reset(self):
        self._reset_state(); self.filter.reset()

    def set_mode(self, mode: str):
        if mode in self.MODES and mode != self.mode:
            self.mode = mode; self.reset()

    def set_region(self, region):
        self.mapper.region = tuple(float(v) for v in region)

    @property
    def region(self): return self.mapper.region

    def lost(self) -> AirMouseOutput:
        """Hand not visible: release everything, leave the cursor where it is."""
        self.left.update(None); self.right.update(None)
        self._pen = False; self._pen_count = 0; self._scroll_ref = None; self._hold_pt = None
        self._press_raw = None; self._freeze_until = 0.0
        return AirMouseOutput(None, False, False, 0, "NO HAND")

    # ------------------------------------------------------------------ helpers
    def _hold_at(self, filt):
        if self._hold_pt is None:
            self._hold_pt = np.array(self._last_target if self._last_target is not None else filt, dtype=float)
        return self._hold_pt

    def _end_hold(self, filt):
        if self._hold_pt is not None:
            self._offset = self._hold_pt - filt  # glide from the pinned point, no jump
            self._hold_pt = None

    def _emit(self, pt):
        x = float(min(self.mapper.w - 2, max(2, pt[0]))); y = float(min(self.mapper.h - 2, max(2, pt[1])))
        self._last_target = (x, y)
        return (int(round(x)), int(round(y)))

    # ------------------------------------------------------------------ update
    def update(self, landmarks, world=None, gesture=Gesture.NONE, raw_gesture=None, now: float = 0.0) -> AirMouseOutput:
        """landmarks: 21 normalised image points; world: optional metric 3D points;
        gesture: debounced gesture; raw_gesture: this frame's classification."""
        pts = np.asarray(landmarks, dtype=float)
        geo = np.asarray(world, dtype=float) if world is not None else pts
        raw_gesture = gesture if raw_gesture is None else raw_gesture
        dt = 0.0 if self._last_t is None else max(0.0, now - self._last_t); self._last_t = now
        # glide the post-hold offset back to zero (~0.25 s time constant)
        if dt > 0 and self._hold_pt is None and not self.left.pinched:
            self._offset *= math.exp(-dt / 0.25)
        if self.mode == "draw":
            return self._update_draw(pts, geo, raw_gesture, now)
        return self._update_mouse(pts, geo, gesture, now)

    def _update_mouse(self, pts, geo, gesture, now):
        anchor = palm_center(pts)[:2]
        raw = np.array(self.mapper.to_screen(anchor[0], anchor[1]))
        filt = self.filter.update(raw, now)
        r_idx = pinch_ratio(geo, 8); r_mid = pinch_ratio(geo, 12); curled = index_curled(geo)
        # left uses index unless the middle finger is clearly the one touching the thumb
        left_in = r_idx if (self.left.pinched or (not curled and r_idx <= r_mid * 1.15)) else 9.9
        was_left = self.left.pinched; left = self.left.update(left_in)
        right_in = r_mid if (self.right.pinched or (not left and r_mid < r_idx * 0.75)) else 9.9
        was_right = self.right.pinched; right = self.right.update(right_in)
        out = AirMouseOutput(anchor=(float(anchor[0]), float(anchor[1])), pinch=float(r_idx))

        if left and not was_left:                      # press: pin cursor so the click lands on target
            self._hold_at(filt + self._offset); self._freeze_until = now + self.click_freeze_s; self._press_raw = raw.copy()
        if was_left and not left:                      # release: brief pin avoids a flick on release
            self._end_hold(filt); self._hold_pt = np.array(self._last_target if self._last_target else filt)
            self._freeze_until = now + self.release_freeze_s; self._press_raw = None
        if right and not was_right:
            out.right_click = True; self._hold_at(filt + self._offset); self._freeze_until = now + 0.3

        frozen = now < self._freeze_until
        if left and frozen and self._press_raw is not None and np.linalg.norm(raw - self._press_raw) > self.drag_start_px:
            frozen = False; self._freeze_until = 0.0   # clear intent to drag: start moving now

        scrolling = (gesture == Gesture.INDEX_MIDDLE) and not left
        fist = (gesture == Gesture.FIST) and not left
        if scrolling:
            hold = self._hold_at(filt + self._offset)
            if self._scroll_ref is None: self._scroll_ref = float(anchor[1])
            dy = self._scroll_ref - float(anchor[1])   # + when the hand moves up
            notches = int(dy / self.scroll_step)
            if notches:
                self._scroll_ref -= notches * self.scroll_step
                out.scroll = -notches if self.scroll_invert else notches
            out.target = self._emit(hold); out.status = "SCROLL (move hand up/down)"
        elif fist:
            self._scroll_ref = None
            out.target = self._emit(self._hold_at(filt + self._offset)); out.status = "HOLD (fist)"
        elif frozen:
            self._scroll_ref = None
            out.target = self._emit(self._hold_at(filt + self._offset))
            out.status = "CLICK" if left else ("RIGHT CLICK" if right else "MOVE")
        else:
            self._scroll_ref = None
            self._end_hold(filt)
            out.target = self._emit(filt + self._offset)
            out.status = "DRAG (button held)" if left else "MOVE"
        out.button_down = left
        return out

    def _update_draw(self, pts, geo, raw_gesture, now):
        tip = pts[8][:2]
        raw = np.array(self.mapper.to_screen(tip[0], tip[1]))
        filt = self.filter.update(raw, now)
        # NONE (ambiguous frame) keeps the current pen state so strokes don't break up.
        if raw_gesture in self._PEN_DOWN: want = True
        elif raw_gesture in self._PEN_UP: want = False
        else: want = self._pen
        if want != self._pen:
            self._pen_count += 1
            if self._pen_count >= self.pen_confirm: self._pen = want; self._pen_count = 0
        else:
            self._pen_count = 0
        self._end_hold(filt)
        target = self._emit(filt + self._offset)
        return AirMouseOutput(target, self._pen, False, 0,
                              "DRAW: PEN DOWN (drawing)" if self._pen else "DRAW: PEN UP (index only = draw)",
                              (float(tip[0]), float(tip[1])), float(pinch_ratio(geo, 8)))
