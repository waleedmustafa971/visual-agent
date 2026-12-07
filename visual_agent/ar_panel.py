"""Augmented-reality control panel drawn inside the camera preview.

A floating launcher button lives in the camera view. "Touch" = point at a button
with your index finger (index only, or index + middle) and hold still for a moment
(dwell); a ring fills while you hold. Touching the launcher opens the Tools menu;
touching a tool opens it inside the camera view.

Tools (choose with `ar_panel.tools` in config.yaml; default: paint, sheet):
  * Open windows - a glass panel with live thumbnails of your open windows (like the window
    switchers of Vision Pro / Quest). Point + hold a window to take it into AR (request
    "window:<hwnd>"); it then works like an AR app below and goes back where it was afterwards.
  * Windows apps in AR (Windows Paint) - the real app appears as a floating window inside the
    camera view and you use it with your hand (pinch = click / drag, two fingers = scroll).
    The panel queues a request ("app:<name>", `pop_requests()`) and switches to the "app" view,
    whose only button is the close button; main.py + ar_app.py run the app session.
  * Drawing sheet - a translucent sheet of paper floating in the camera view.
    pen="pinch" (default): pinch thumb + index = pen down (draws), open the pinch = pen up,
    so every stroke has a clear start and end. pen="point": index finger only = draws.
    Toolbar: colours, pen size, eraser, clear, save (PNG in drawings/), close.

Local UI only: nothing here moves the mouse, presses keys or leaves this device.
While the panel is in use it *captures* the hand (`ARPanel.update` returns True),
and the caller suspends desktop actions so touching AR buttons never clicks or
scrolls whatever is behind the preview.

Layout is in normalised frame coordinates (0..1, mirrored like the preview), so it
works at any camera resolution.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from visual_agent.gestures import Gesture, PinchDetector
from visual_agent.smoothing import OneEuroFilter

TOUCH_POSES = (Gesture.INDEX_ONLY, Gesture.INDEX_MIDDLE)   # index finger pointing = can touch
PEN_POSE = Gesture.INDEX_ONLY

# name -> label shown in the Tools menu. Add new tools here and in ARPanel._open_tool / render.
TOOLS = [("windows", "Open windows"), ("paint", "Windows Paint"), ("sheet", "Drawing sheet")]
LAUNCH_TOOLS = {"paint"}     # real Windows apps shown in AR (session handled by main.py + ar_app.py)
DEFAULT_TOOLS = ("windows", "paint", "sheet")
APP_CLOSE = (0.88, 0.015, 0.985, 0.115)   # close button of an AR app (above the app panel, top right)
PICKER = (0.03, 0.15, 0.97, 0.975)        # window picker glass panel
PICKER_GRID = (0.05, 0.29, 0.95, 0.96)    # tile area inside it
PICKER_COLS, PICKER_ROWS = 3, 2
PICKER_CLOSE = (0.885, 0.165, 0.955, 0.24)
PICKER_NEXT = (0.80, 0.165, 0.87, 0.24)
PICKER_PREV = (0.715, 0.165, 0.785, 0.24)

COLORS = [  # BGR
    ("black", (30, 30, 30)), ("red", (40, 40, 220)), ("blue", (220, 110, 30)),
    ("green", (50, 160, 40)), ("purple", (170, 50, 150)),
]
PEN_SIZES = (3, 7, 14)   # canvas pixels
ERASER_SCALE = 4         # eraser = pen size x this

LAUNCHER = (0.865, 0.15, 0.965, 0.28)
MENU_X = (0.60, 0.97)
MENU_TOP = 0.31
TILE_H = 0.12
SHEET_TOOLBAR = (0.10, 0.185, 0.84, 0.29)
SHEET_AREA = (0.10, 0.30, 0.84, 0.96)
CANVAS_SIZE = (900, 600)  # (w, h): drawing resolution, independent of the camera


@dataclass
class Button:
    id: str
    rect: tuple          # (x0, y0, x1, y1) normalised
    label: str = ""
    dwell: float | None = None   # None = panel default
    color: tuple | None = None   # swatch colour (BGR)

    def contains(self, p) -> bool:
        x0, y0, x1, y1 = self.rect
        return x0 <= p[0] <= x1 and y0 <= p[1] <= y1


def _in_rect(p, rect) -> bool:
    x0, y0, x1, y1 = rect
    return x0 <= p[0] <= x1 and y0 <= p[1] <= y1


class DwellTracker:
    """Hold-to-touch. Fires once after `dwell` seconds on the same button; the finger
    must leave the button before it can fire again (no repeat-fire while resting)."""
    def __init__(self):
        self.hover = None; self.since = 0.0; self.spent = False

    def update(self, hit, now: float, dwell: float):
        if hit != self.hover:
            self.hover = hit; self.since = now; self.spent = False
            return None
        if hit is None or self.spent: return None
        if now - self.since >= dwell:
            self.spent = True; return hit
        return None

    def progress(self, now: float, dwell: float) -> float:
        if self.hover is None or self.spent: return 0.0
        return min(1.0, max(0.0, (now - self.since) / max(1e-3, dwell)))

    def reset(self): self.hover = None; self.since = 0.0; self.spent = False


class PenState:
    """Pen down/up with frame confirmation, so a 1-frame misread never starts or
    breaks a stroke."""
    def __init__(self, down_frames: int = 2, up_frames: int = 2):
        self.down_frames = down_frames; self.up_frames = up_frames; self.down = False; self._n = 0

    def update(self, want_down: bool) -> bool:
        if want_down != self.down:
            self._n += 1
            if self._n >= (self.down_frames if want_down else self.up_frames):
                self.down = want_down; self._n = 0
        else:
            self._n = 0
        return self.down

    def reset(self): self.down = False; self._n = 0


class DrawingSheet:
    """The drawing surface: ink + coverage mask at a fixed resolution."""
    def __init__(self, area=SHEET_AREA, size=CANVAS_SIZE):
        self.area = area; self.w, self.h = size
        self.ink = np.zeros((self.h, self.w, 3), np.uint8)
        self.mask = np.zeros((self.h, self.w), np.uint8)
        self.color_name, self.color = COLORS[0]
        self.size_idx = 1; self.eraser = False
        self._last = None; self.strokes = 0

    @property
    def pen_px(self) -> int:
        return PEN_SIZES[self.size_idx] * (ERASER_SCALE if self.eraser else 1)

    def to_canvas(self, p):
        x0, y0, x1, y1 = self.area
        u = (p[0] - x0) / (x1 - x0); v = (p[1] - y0) / (y1 - y0)
        return int(round(u * (self.w - 1))), int(round(v * (self.h - 1)))

    def contains(self, p) -> bool: return _in_rect(p, self.area)

    def draw_to(self, p):
        import cv2
        c = self.to_canvas(p)
        start = self._last if self._last is not None else c
        if self._last is None: self.strokes += 1
        if self.eraser:
            cv2.line(self.mask, start, c, 0, self.pen_px, cv2.LINE_AA)
        else:
            cv2.line(self.ink, start, c, self.color, self.pen_px, cv2.LINE_AA)
            cv2.line(self.mask, start, c, 255, self.pen_px, cv2.LINE_AA)
        self._last = c

    def lift(self): self._last = None

    def clear(self):
        self.ink[:] = 0; self.mask[:] = 0; self._last = None; self.strokes = 0

    @property
    def is_empty(self) -> bool: return not self.mask.any()

    def composite(self, background=(255, 255, 255)):
        """Drawing on a solid background (what gets saved)."""
        bg = np.empty_like(self.ink); bg[:] = background
        a = (self.mask.astype(np.float32) / 255.0)[..., None]
        return (self.ink * a + bg * (1 - a)).astype(np.uint8)

    def save(self, folder="drawings") -> Path:
        import cv2
        d = Path(folder); d.mkdir(parents=True, exist_ok=True)
        path = d / time.strftime("sheet_%Y%m%d_%H%M%S.png")
        n = 1
        while path.exists():
            path = d / time.strftime(f"sheet_%Y%m%d_%H%M%S_{n}.png"); n += 1
        if not cv2.imwrite(str(path), self.composite()):
            raise OSError(f"could not write {path}")
        return path


class ARPanel:
    """Launcher -> Tools menu -> tool. Call update() every frame, render() after the HUD."""
    def __init__(self, enabled: bool = True, dwell_seconds: float = 0.6, save_dir: str = "drawings",
                 sheet_opacity: float = 0.82, log=None, pen_mode: str = "pinch", pinch_threshold: float = 0.28,
                 tools=DEFAULT_TOOLS):
        self.enabled = bool(enabled); self.dwell = float(dwell_seconds); self.save_dir = save_dir
        self.pen_mode = "point" if str(pen_mode).lower() == "point" else "pinch"
        # hysteresis: press below threshold, release only above threshold*1.5 -> strokes do not chop
        self.pinch = PinchDetector(pinch_threshold, release_factor=1.5, confirm_frames=2)
        self.sheet_opacity = float(sheet_opacity); self.log = log
        self.view = "closed"            # closed | menu | <tool name>
        self.sheet = DrawingSheet()
        self.dwell_t = DwellTracker(); self.pen = PenState()
        self.tip_filter = OneEuroFilter(min_cutoff=2.0, beta=10.0, d_cutoff=1.0)
        self.tip = None; self.pose = Gesture.NONE; self.drawing = False
        self._pen_block_until = 0.0; self.toast = ""; self._toast_until = 0.0
        self.requests: list[str] = []
        self.app = None                 # name of the app open in AR (view "app")
        self.picker_items = []          # [(hwnd, title, process, thumbnail)] fed by main.py (ar_app.WindowCatalog)
        self.picker_page = 0
        self._stale = None              # button under the finger when a view opened ("*" = not yet known)
        self._thumb_cache = {}          # (hwnd, w, h) -> (source thumbnail, scaled copy)
        self.set_tools(tools)

    def set_tools(self, names):
        known = dict(TOOLS)
        self.tools = [(n, known[n]) for n in (names or DEFAULT_TOOLS) if n in known] or [TOOLS[0]]
        if self.view not in ("closed", "menu") and self.view not in dict(self.tools): self.close()

    def pop_requests(self) -> list[str]:
        out, self.requests = self.requests, []
        return out

    # ------------------------------------------------------------------ state
    @property
    def active(self) -> bool:
        """A menu or tool is open (the hand belongs to the AR panel)."""
        return self.enabled and self.view != "closed"

    def set_enabled(self, on: bool):
        self.enabled = bool(on)
        if not on: self.close()

    def close(self):
        self.view = "closed"; self.app = None; self.dwell_t.reset(); self.pen.reset(); self.pinch.reset()
        self.sheet.lift(); self.drawing = False

    def lost(self):
        """Hand gone: lift the pen, cancel any touch in progress."""
        self.tip = None; self.tip_filter.reset(); self.dwell_t.reset(); self.pen.reset(); self.pinch.reset()
        self.sheet.lift(); self.drawing = False

    def _say(self, text, now, seconds=2.5):
        self.toast = text; self._toast_until = now + seconds
        if self.log: self.log.info("AR panel: %s", text)

    # ------------------------------------------------------------------ layout
    def buttons(self) -> list[Button]:
        if not self.enabled: return []
        if self.view == "app":       # a real app fills the panel; only its close button is ours
            return [Button("close_app", APP_CLOSE, "CLOSE", dwell=self.dwell)]
        if self.view == "picker":
            return self._picker_buttons()
        btns = [Button("launcher", LAUNCHER, "Tools", dwell=self.dwell)]
        if self.view == "menu":
            for i, (name, label) in enumerate(self.tools):
                y0 = MENU_TOP + 0.05 + i * (TILE_H + 0.02)
                btns.append(Button(f"tool:{name}", (MENU_X[0] + 0.02, y0, MENU_X[1] - 0.02, y0 + TILE_H), label))
        elif self.view == "sheet":
            items = [Button(f"color:{n}", (0, 0, 0, 0), "", color=c) for n, c in COLORS]
            items += [Button("size", (0, 0, 0, 0), "Size"), Button("eraser", (0, 0, 0, 0), "Erase"),
                      Button("clear", (0, 0, 0, 0), "Clear", dwell=max(1.0, self.dwell * 1.6)),
                      Button("save", (0, 0, 0, 0), "Save"), Button("close", (0, 0, 0, 0), "Close")]
            x0, y0, x1, y1 = SHEET_TOOLBAR; n = len(items); bw = (x1 - x0) / n; pad = 0.004
            for i, b in enumerate(items):
                b.rect = (x0 + i * bw + pad, y0 + 0.012, x0 + (i + 1) * bw - pad, y1 - 0.012)
            btns += items
        return btns

    @property
    def picker_pages(self) -> int:
        per = PICKER_COLS * PICKER_ROWS
        return max(1, (len(self.picker_items) + per - 1) // per)

    def _picker_buttons(self) -> list[Button]:
        btns = [Button("picker_close", PICKER_CLOSE, "X")]
        if self.picker_pages > 1:
            btns += [Button("page_prev", PICKER_PREV, "<"), Button("page_next", PICKER_NEXT, ">")]
        per = PICKER_COLS * PICKER_ROWS
        self.picker_page = min(self.picker_page, self.picker_pages - 1)
        page = self.picker_items[self.picker_page * per:(self.picker_page + 1) * per]
        x0, y0, x1, y1 = PICKER_GRID; gap = 0.02
        cw = (x1 - x0 - gap * (PICKER_COLS - 1)) / PICKER_COLS; ch = (y1 - y0 - gap * (PICKER_ROWS - 1)) / PICKER_ROWS
        for i, (hwnd, title, _proc, _thumb) in enumerate(page):
            c, r = i % PICKER_COLS, i // PICKER_COLS
            tx, ty = x0 + c * (cw + gap), y0 + r * (ch + gap)
            btns.append(Button(f"win:{hwnd}", (tx, ty, tx + cw, ty + ch), title))
        return btns

    def menu_rect(self):
        return (MENU_X[0], MENU_TOP, MENU_X[1], MENU_TOP + 0.07 + len(self.tools) * (TILE_H + 0.02))

    # ------------------------------------------------------------------ input
    def update(self, tip, pose: Gesture, now: float, hand_present: bool = True, busy: bool = False,
               pinch: float | None = None, thumb=None, pinch_threshold: float | None = None,
               interactive: bool = True) -> bool:
        """Feed one frame. tip = index fingertip (x, y) normalised, or None when there is
        no fresh landmark this frame; hand_present=False when the hand is gone.
        busy=True while the desktop air mouse is holding a button (the closed launcher
        then ignores the finger so a drag is never interrupted).
        pinch = thumb-index pinch ratio this frame, thumb = thumb tip (x, y): used by pen="pinch".
        interactive=False when the preview window cannot be seen (e.g. covered by a maximised
        Paint): the panel then ignores the hand, so an invisible menu never captures it.
        Returns True when the AR panel captures the hand this frame."""
        if not self.enabled: return False
        if not interactive:
            self.lost(); return False
        if not hand_present:
            self.lost(); return self.active
        if tip is None:          # stale frame (tracking blip): keep current state
            return self.active or self.dwell_t.hover is not None
        self.pose = pose
        if pinch_threshold is not None: self.pinch.threshold = float(pinch_threshold)
        pinching = False
        if self.view == "sheet" and self.pen_mode == "pinch":
            pinching = self.pinch.update(pinch) and pose != Gesture.FIST   # a fist is not a pen grip
        point = np.asarray(tip[:2], float)
        if pinching and thumb is not None:   # pen nib between thumb and index: no tail when opening
            point = (point + np.asarray(thumb[:2], float)) / 2
        self.tip = self.tip_filter.update(point, now)
        touching = pose in TOUCH_POSES

        # ---- drawing (sheet open, pen inside the drawing area)
        if self.view == "sheet":
            in_area = self.sheet.contains(self.tip)
            ready = in_area and now >= self._pen_block_until
            down = (pinching and ready) if self.pen_mode == "pinch" else self.pen.update(pose == PEN_POSE and ready)
            if down and in_area:
                self.sheet.draw_to(self.tip); self.drawing = True
                self.dwell_t.reset()
                return True
            self.sheet.lift(); self.drawing = False

        # ---- touching buttons
        hit = None
        if touching and not (busy and self.view == "closed"):
            for b in self.buttons():
                if b.contains(self.tip): hit = b; break
        if self._stale is not None:   # a view just opened: the button under the finger is not a choice yet
            hid = hit.id if hit else None
            if self._stale == "*": self._stale = hid
            elif hid != self._stale: self._stale = None
            if self._stale is not None: hit = None
        fired = self.dwell_t.update(hit.id if hit else None, now, self._dwell_for(hit))
        if fired:
            before = (self.view, self.picker_page)
            self._press(fired, now)
            if (self.view, self.picker_page) != before:
                self._stale = "*"; self.dwell_t.reset()
        if self.view == "app":       # the hand uses the app; it is only captured while resting on CLOSE
            return hit is not None and now - self.dwell_t.since > 0.15
        # closed: only the launcher captures, and only once the finger rests on it
        return self.active or (hit is not None and now - self.dwell_t.since > 0.15)

    def _dwell_for(self, b) -> float:
        return self.dwell if b is None or b.dwell is None else b.dwell

    def _press(self, bid: str, now: float):
        if bid == "launcher":
            self.view = "closed" if self.view == "menu" else "menu"
            self.pen.reset(); self.sheet.lift()
            if self.log: self.log.info("AR panel: %s", "menu opened" if self.view == "menu" else "closed")
        elif bid.startswith("tool:"):
            self._open_tool(bid.split(":", 1)[1], now)
        elif bid.startswith("color:"):
            name = bid.split(":", 1)[1]
            self.sheet.color_name, self.sheet.color = name, dict(COLORS)[name]
            self.sheet.eraser = False; self._say(f"Pen colour: {name}", now, 1.2)
        elif bid == "size":
            self.sheet.size_idx = (self.sheet.size_idx + 1) % len(PEN_SIZES)
            self._say(f"Pen size: {['small', 'medium', 'large'][self.sheet.size_idx]}", now, 1.2)
        elif bid == "eraser":
            self.sheet.eraser = not self.sheet.eraser
            self._say("Eraser on" if self.sheet.eraser else "Eraser off", now, 1.2)
        elif bid == "clear":
            self.sheet.clear(); self._say("Sheet cleared", now, 1.5)
        elif bid == "save":
            if self.sheet.is_empty: self._say("Nothing to save yet", now, 1.5)
            else:
                try: self._say(f"Saved {self.sheet.save(self.save_dir)}", now, 3.0)
                except Exception as e: self._say(f"Save failed: {e}", now, 3.0)
        elif bid.startswith("win:"):
            hwnd = int(bid.split(":", 1)[1])
            title = next((t for h, t, *_ in self.picker_items if h == hwnd), "window")
            self.close(); self.requests.append(f"window:{hwnd}"); self.view = "app"; self.app = title
            self._say(f"Opening {title[:40]} in AR...", now, 3.0)
        elif bid in ("page_prev", "page_next"):
            self.picker_page = (self.picker_page + (1 if bid == "page_next" else -1)) % self.picker_pages
        elif bid == "picker_close":
            self.close()
        elif bid == "close_app":
            self.close(); self._say("App closed", now, 2.0)
        elif bid == "close":
            self.close(); self._say("Sheet closed (your drawing is kept)", now, 2.0)

    def _open_tool(self, name: str, now: float):
        if name in LAUNCH_TOOLS:
            self.close(); self.requests.append(f"app:{name}"); self.view = "app"; self.app = name
            self._say(f"Opening {dict(TOOLS).get(name, name)} in AR...", now, 3.0)
            return
        if name == "windows":
            self.view = "picker"; self.picker_page = 0
            if self.log: self.log.info("AR panel: window picker opened")
            return
        self.view = name; self.pen.reset(); self.pinch.reset(); self.sheet.lift()
        self._pen_block_until = now + 0.6  # finger is still where the tile was: don't scribble
        if self.log: self.log.info("AR panel: opened tool %s", name)

    @property
    def hint(self) -> str:
        if self.view == "app": return "point + hold = click | pinch + move = draw / drag | two fingers = scroll | hold CLOSE to leave"
        if self.view == "sheet":
            if self.pen_mode == "pinch": return "SHEET: pinch = draw | open = stop | point + hold = touch"
            return "SHEET: 1 finger = draw | 2 fingers = move | point + hold = touch"
        if self.view == "menu": return "TOOLS: point + hold on a tool to open | touch X to close"
        if self.view == "picker": return "WINDOWS: point + hold a window to open it in AR"
        return ""

    # ------------------------------------------------------------------ render
    def render(self, frame, now: float | None = None):
        if not self.enabled: return frame
        try: import cv2
        except ImportError: return frame
        now = time.monotonic() if now is None else now
        h, w = frame.shape[:2]
        px = lambda r: (int(r[0] * w), int(r[1] * h), int(r[2] * w), int(r[3] * h))
        btns = self.buttons(); hover = self.dwell_t.hover

        if self.view == "sheet": self._render_sheet(frame, px, cv2)
        if self.view == "picker": self._render_picker_panel(frame, px, cv2)
        if self.view == "menu":
            _panel(frame, px(self.menu_rect()), (40, 30, 20), 0.72, cv2)
            x0, y0, _, _ = px(self.menu_rect())
            cv2.putText(frame, "TOOLS", (x0 + 12, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 230, 180), 2, cv2.LINE_AA)

        for b in btns:
            r = px(b.rect); hot = b.id == hover
            if b.id == "launcher":
                self._render_launcher(frame, r, hot, cv2)
            elif b.id == "close_app":
                _panel(frame, r, (40, 40, 200) if hot else (30, 30, 150), 0.9, cv2, border=(255, 255, 255), thick=2)
                (tw, th), _ = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.putText(frame, b.label, ((r[0] + r[2] - tw) // 2, (r[1] + r[3] + th) // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            elif b.id.startswith("win:"):
                self._render_window_tile(frame, b, r, hot, cv2)
            elif b.id in ("picker_close", "page_prev", "page_next"):
                c = ((r[0] + r[2]) // 2, (r[1] + r[3]) // 2); rad = min(r[2] - r[0], r[3] - r[1]) // 2
                _glass(frame, r, rad, cv2, tint=(90, 80, 75) if hot else (60, 55, 50), blur=False)
                _rounded_border(frame, r, rad, (255, 255, 255), 1, cv2)
                if b.id == "picker_close":
                    d = rad // 3
                    cv2.line(frame, (c[0] - d, c[1] - d), (c[0] + d, c[1] + d), (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(frame, (c[0] - d, c[1] + d), (c[0] + d, c[1] - d), (255, 255, 255), 2, cv2.LINE_AA)
                else:
                    d = rad // 3; sgn = -1 if b.id == "page_prev" else 1
                    cv2.line(frame, (c[0] - sgn * d // 2, c[1] - d), (c[0] + sgn * d // 2, c[1]), (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(frame, (c[0] + sgn * d // 2, c[1]), (c[0] - sgn * d // 2, c[1] + d), (255, 255, 255), 2, cv2.LINE_AA)
            elif b.id.startswith("tool:"):
                _panel(frame, r, (120, 80, 30) if hot else (90, 60, 25), 0.85, cv2, border=(255, 210, 120))
                {"tool:paint": _palette_icon, "tool:windows": _windows_icon}.get(b.id, _pencil_icon)(
                    frame, (r[0] + 26, (r[1] + r[3]) // 2), cv2)
                cv2.putText(frame, b.label, (r[0] + 50, (r[1] + r[3]) // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 1, cv2.LINE_AA)
            else:
                self._render_tool_button(frame, b, r, hot, cv2)
            if hot:
                p = self.dwell_t.progress(now, self._dwell_for(b))
                if p > 0 and b.id.startswith("win:"):   # tiles: a bar filling along the bottom edge
                    y = r[3] - 3; x1 = r[0] + 8 + int((r[2] - r[0] - 16) * p)
                    cv2.line(frame, (r[0] + 8, y), (max(r[0] + 8, x1), y), (0, 255, 255), 4, cv2.LINE_AA)
                elif p > 0: _ring(frame, r, p, cv2)

        if self.tip is not None:
            c = (int(self.tip[0] * w), int(self.tip[1] * h))
            if self.view == "sheet" and self.sheet.contains(self.tip):
                rad = max(3, int(self.sheet.pen_px * (SHEET_AREA[2] - SHEET_AREA[0]) * w / self.sheet.w / 2) + 1)
                if self.sheet.eraser: cv2.circle(frame, c, rad + 2, (120, 120, 120), 1, cv2.LINE_AA)
                elif self.drawing: cv2.circle(frame, c, rad, self.sheet.color, -1, cv2.LINE_AA)
                else: cv2.circle(frame, c, rad + 2, self.sheet.color, 1, cv2.LINE_AA)
            elif (self.active and self.view != "app") or hover is not None:
                cv2.circle(frame, c, 7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, c, 2, (255, 255, 255), -1, cv2.LINE_AA)

        if self.toast and now < self._toast_until:
            (tw, th), _ = cv2.getTextSize(self.toast, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            x = max(4, (w - tw) // 2); y = h - 70
            _panel(frame, (x - 10, y - th - 10, x + tw + 10, y + 10), (20, 20, 20), 0.75, cv2)
            cv2.putText(frame, self.toast, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return frame

    def _render_picker_panel(self, frame, px, cv2):
        r = px(PICKER); _glass(frame, r, 18, cv2); _rounded_border(frame, r, 18, (235, 235, 235), 1, cv2)
        cv2.putText(frame, "Open windows", (r[0] + 18, r[1] + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        n = len(self.picker_items)
        sub = f"{n} window{'s' if n != 1 else ''}" + (f"  -  page {self.picker_page + 1}/{self.picker_pages}" if self.picker_pages > 1 else "")             + "   |   point + hold a window to open it in AR"
        cv2.putText(frame, sub, (r[0] + 20, r[1] + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
        if not n:
            cv2.putText(frame, "Looking for open windows...", (r[0] + 40, (r[1] + r[3]) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (230, 230, 230), 1, cv2.LINE_AA)

    def _render_window_tile(self, frame, b, r, hot, cv2):
        if hot: r = (r[0] - 4, r[1] - 4, r[2] + 4, r[3] + 4)          # hovered tile lifts towards you
        r = (max(0, r[0]), max(0, r[1]), min(frame.shape[1], r[2]), min(frame.shape[0], r[3]))
        _glass(frame, r, 12, cv2, tint=(110, 100, 95) if hot else (75, 70, 66), blur=False)
        _rounded_border(frame, r, 12, (255, 255, 255) if hot else (170, 170, 170), 2 if hot else 1, cv2)
        hwnd = int(b.id.split(":", 1)[1])
        thumb = next((t for h, _, _, t in self.picker_items if h == hwnd), None)
        pad = 6; tx0, ty0, tx1 = r[0] + pad, r[1] + pad, r[2] - pad; ty1 = r[1] + int((r[3] - r[1]) * 0.76)
        if thumb is not None and tx1 - tx0 > 4 and ty1 - ty0 > 4:
            aw, ah = tx1 - tx0, ty1 - ty0; s = min(aw / thumb.shape[1], ah / thumb.shape[0])
            tw, th = max(1, int(thumb.shape[1] * s)), max(1, int(thumb.shape[0] * s))
            key = (hwnd, tw, th)
            cached = self._thumb_cache.get(key)
            if cached is None or cached[0] is not thumb:      # re-scale only when a new capture arrives
                cached = (thumb, cv2.resize(thumb, (tw, th), interpolation=cv2.INTER_AREA))
                if len(self._thumb_cache) > 64: self._thumb_cache.clear()
                self._thumb_cache[key] = cached
            img = cached[1]
            ox, oy = tx0 + (aw - tw) // 2, ty0 + (ah - th) // 2
            _paste_rounded(frame[oy:oy + th, ox:ox + tw], img, 7)
        else:
            cv2.putText(frame, "minimised" if thumb is None else "", (tx0 + 10, (ty0 + ty1) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
        title = b.label; maxw = r[2] - r[0] - 2 * pad
        while title and cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0] > maxw:
            title = title[:-2] + "~" if len(title) > 2 else ""
        cv2.putText(frame, title, (r[0] + pad + 2, r[3] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    def _render_launcher(self, frame, r, hot, cv2):
        c = ((r[0] + r[2]) // 2, (r[1] + r[3]) // 2); rad = min(r[2] - r[0], r[3] - r[1]) // 2 - 2
        overlay = frame.copy()
        cv2.circle(overlay, c, rad, (160, 110, 40) if (hot or self.view != "closed") else (90, 60, 25), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.circle(frame, c, rad, (255, 210, 120), 2, cv2.LINE_AA)
        if self.view == "menu":   # X = close
            d = rad // 3
            cv2.line(frame, (c[0] - d, c[1] - d), (c[0] + d, c[1] + d), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(frame, (c[0] - d, c[1] + d), (c[0] + d, c[1] - d), (255, 255, 255), 2, cv2.LINE_AA)
        else:                     # 2x2 grid = tools
            s = rad // 4; g = max(2, rad // 10)
            for dx in (-1, 1):
                for dy in (-1, 1):
                    x0 = c[0] + (g if dx > 0 else -g - s); y0 = c[1] + (g if dy > 0 else -g - s)
                    cv2.rectangle(frame, (x0, y0), (x0 + s, y0 + s), (255, 255, 255), -1)
        cv2.putText(frame, "TOOLS", (c[0] - 22, r[3] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 230, 180), 1, cv2.LINE_AA)

    def _render_tool_button(self, frame, b, r, hot, cv2):
        selected = (b.color is not None and not self.sheet.eraser and b.color == self.sheet.color) or \
                   (b.id == "eraser" and self.sheet.eraser)
        _panel(frame, r, (235, 235, 235) if not hot else (210, 225, 245), 0.92, cv2,
               border=(255, 140, 0) if selected else (150, 150, 150), thick=3 if selected else 1)
        cx, cy = (r[0] + r[2]) // 2, (r[1] + r[3]) // 2
        if b.color is not None:
            cv2.circle(frame, (cx, cy), max(5, min(r[2] - r[0], r[3] - r[1]) // 3), b.color, -1, cv2.LINE_AA)
        elif b.id == "size":
            rad = [2, 4, 7][self.sheet.size_idx]
            cv2.circle(frame, (cx, cy - 5), rad, (40, 40, 40), -1, cv2.LINE_AA)
            cv2.putText(frame, b.label, (r[0] + 4, r[3] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (40, 40, 40), 1, cv2.LINE_AA)
        else:
            (tw, _), _ = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            col = (30, 30, 200) if b.id in ("clear", "close") else (40, 40, 40)
            cv2.putText(frame, b.label, (cx - tw // 2, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    def _render_sheet(self, frame, px, cv2):
        tb = px(SHEET_TOOLBAR); _panel(frame, tb, (60, 60, 60), 0.55, cv2)
        x0, y0, x1, y1 = px(SHEET_AREA)
        x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
        if x1 - x0 < 4 or y1 - y0 < 4: return
        area = frame[y0:y1, x0:x1]
        paper = cv2.addWeighted(area, 1.0 - self.sheet_opacity, np.full_like(area, 255), self.sheet_opacity, 0)
        ink = cv2.resize(self.sheet.ink, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        a = (cv2.resize(self.sheet.mask, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)[..., None]
        area[:] = (ink * a + paper * (1 - a)).astype(np.uint8)
        cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (255, 140, 0), 2)


# ---------------------------------------------------------------------- drawing helpers
def _panel(frame, r, color, alpha, cv2, border=None, thick=1):
    x0, y0, x1, y1 = [int(v) for v in r]
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if x1 <= x0 or y1 <= y0: return
    roi = frame[y0:y1, x0:x1]
    roi[:] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, color), alpha, 0)
    if border is not None: cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), border, thick, cv2.LINE_AA)


def _ring(frame, r, progress, cv2):
    """Touch progress: a ring round square buttons, a filling bar under wide ones."""
    if (r[2] - r[0]) > 1.6 * (r[3] - r[1]):
        y = r[3] - 4; x1 = r[0] + int((r[2] - r[0]) * progress)
        cv2.line(frame, (r[0] + 2, y), (max(r[0] + 2, x1 - 2), y), (0, 255, 255), 4, cv2.LINE_AA)
        return
    c = ((r[0] + r[2]) // 2, (r[1] + r[3]) // 2)
    rad = max(r[2] - r[0], r[3] - r[1]) // 2 + 4
    cv2.ellipse(frame, c, (rad, rad), -90, 0, int(360 * progress), (0, 255, 255), 3, cv2.LINE_AA)


def _pencil_icon(frame, c, cv2):
    x, y = c
    pts = np.array([[x - 12, y + 10], [x + 6, y - 8], [x + 11, y - 3], [x - 7, y + 15]], np.int32)
    cv2.fillPoly(frame, [pts], (0, 200, 255), cv2.LINE_AA)
    cv2.line(frame, (x - 12, y + 10), (x - 14, y + 17), (255, 255, 255), 2, cv2.LINE_AA)


def _palette_icon(frame, c, cv2):
    x, y = c
    cv2.ellipse(frame, (x, y), (15, 12), 0, 0, 360, (210, 230, 245), -1, cv2.LINE_AA)
    cv2.circle(frame, (x + 6, y + 5), 3, (90, 60, 25), -1, cv2.LINE_AA)   # thumb hole
    for (dx, dy), col in zip(((-8, -4), (-2, -7), (5, -5), (-7, 4)),
                             ((40, 40, 220), (50, 160, 40), (220, 110, 30), (0, 200, 255))):
        cv2.circle(frame, (x + dx, y + dy), 3, col, -1, cv2.LINE_AA)


def _windows_icon(frame, c, cv2):
    x, y = c
    for dx, dy, col in ((-13, -10, (255, 220, 160)), (1, -10, (255, 255, 255)), (-13, 2, (255, 255, 255)), (1, 2, (255, 220, 160))):
        cv2.rectangle(frame, (x + dx, y + dy), (x + dx + 11, y + dy + 9), col, -1, cv2.LINE_AA)


# ---------------------------------------------------------------------- glass look (Vision Pro / Quest style)
def _rounded_mask(h, w, r, cv2):
    m = np.zeros((h, w), np.uint8); r = int(max(1, min(r, h // 2, w // 2)))
    cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 255, -1); cv2.rectangle(m, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return m


_CORNERS = {}


def _corner(r: int) -> np.ndarray:
    """Top-left r x r corner of a rounded rectangle: True = inside."""
    if r not in _CORNERS:
        y, x = np.mgrid[0:r, 0:r] + 0.5
        _CORNERS[r] = (x - r) ** 2 + (y - r) ** 2 <= r * r
    return _CORNERS[r]


def _paste_rounded(dst, src, radius):
    """dst[:] = src with rounded corners (dst shows through outside them). Only the four corner
    squares are masked, so it costs about a plain copy (a full-size float blend took ~30 ms)."""
    h, w = dst.shape[:2]; r = int(max(1, min(radius, h // 2, w // 2)))
    c = _corner(r)
    keep = [(slice(0, r), slice(0, r), c), (slice(0, r), slice(w - r, w), c[:, ::-1]),
            (slice(h - r, h), slice(0, r), c[::-1, :]), (slice(h - r, h), slice(w - r, w), c[::-1, ::-1])]
    saved = [dst[ys, xs].copy() for ys, xs, _ in keep]
    dst[:] = src
    for (ys, xs, m), old in zip(keep, saved):
        patch = dst[ys, xs]; patch[~m] = old[~m]


def _blend_masked(roi, src, mask, alpha: float = 1.0):
    a = (mask.astype(np.float32) / 255.0 * alpha)[..., None]
    roi[:] = (src.astype(np.float32) * a + roi.astype(np.float32) * (1 - a)).astype(np.uint8)


def _glass(frame, r, radius, cv2, tint=(60, 55, 50), strength=0.42, blur=True):
    """Frosted glass: the camera behind is blurred and tinted, inside a rounded rectangle.
    Blurs a quarter-size copy (looks the same, ~15x cheaper than a full-size sigma-8 blur)."""
    x0, y0, x1, y1 = [int(v) for v in r]
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if x1 - x0 < 8 or y1 - y0 < 8: return
    roi = frame[y0:y1, x0:x1]; h, w = roi.shape[:2]
    if not blur:   # sits on glass that is already frosted: tint only
        _paste_rounded(roi, cv2.addWeighted(roi, 1 - strength, np.full_like(roi, tint), strength, 0), radius)
        return
    small = cv2.resize(roi, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 2)
    small = cv2.addWeighted(small, 1 - strength, np.full_like(small, tint), strength, 0)
    _paste_rounded(roi, cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), radius)


def _rounded_border(frame, r, radius, color, thick, cv2):
    x0, y0, x1, y1 = [int(v) for v in r]; rad = int(max(1, min(radius, (x1 - x0) // 2, (y1 - y0) // 2)))
    for p, q in (((x0 + rad, y0), (x1 - rad, y0)), ((x0 + rad, y1), (x1 - rad, y1)),
                 ((x0, y0 + rad), (x0, y1 - rad)), ((x1, y0 + rad), (x1, y1 - rad))):
        cv2.line(frame, p, q, color, thick, cv2.LINE_AA)
    for (cx, cy), a0 in (((x0 + rad, y0 + rad), 180), ((x1 - rad, y0 + rad), 270), ((x1 - rad, y1 - rad), 0), ((x0 + rad, y1 - rad), 90)):
        cv2.ellipse(frame, (cx, cy), (rad, rad), 0, a0, a0 + 90, color, thick, cv2.LINE_AA)
