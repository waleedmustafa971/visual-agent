"""Smooth OS cursor + button output for the air mouse.

A background thread runs at ~125 Hz and glides the cursor toward the latest
target, so movement looks continuous even though the camera only delivers
~30 updates per second (more move events also give smoother strokes in Paint).

On Windows it uses SendInput (real mouse events: absolute move, left down/up,
right click). That is what paint programs need to register a *drag*; the old
code only had one-shot clicks with a 1.5 s cooldown, so drawing was impossible.

Safety:
- The button is released whenever the hand is lost, control stops, the agent
  pauses or exits (also via atexit).
- If you move the physical mouse, the air mouse yields for 1 s (and releases
  the button) so you can always take over.
- Cursor in the top-left corner (0, 0) = failsafe: release + pause callback.
"""
from __future__ import annotations
import atexit, logging, platform, threading, time

log = logging.getLogger("visual_agent")

_MOVE, _LEFTDOWN, _LEFTUP, _RIGHTDOWN, _RIGHTUP = 0x0001, 0x0002, 0x0004, 0x0008, 0x0010
_VIRTUALDESK, _ABSOLUTE = 0x4000, 0x8000


class _WinBackend:
    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ct = ctypes; self.user32 = ctypes.windll.user32
        try: self.user32.SetProcessDPIAware()  # physical pixels (pyautogui does the same)
        except Exception: pass
        ULONG_PTR = ctypes.c_size_t

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

        class _U(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        self.MOUSEINPUT = MOUSEINPUT; self.INPUT = INPUT; self.POINT = wintypes.POINT
        self.user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
        self.user32.SendInput.restype = wintypes.UINT

    def screen_size(self):
        return int(self.user32.GetSystemMetrics(0)), int(self.user32.GetSystemMetrics(1))

    def position(self):
        p = self.POINT()
        return (int(p.x), int(p.y)) if self.user32.GetCursorPos(self.ct.byref(p)) else None

    def _send(self, flags, dx=0, dy=0, data=0):
        inp = self.INPUT(type=0)
        inp.u.mi = self.MOUSEINPUT(dx, dy, data, flags, 0, 0)
        self.user32.SendInput(1, self.ct.byref(inp), self.ct.sizeof(inp))

    def move(self, x, y):
        vx, vy = self.user32.GetSystemMetrics(76), self.user32.GetSystemMetrics(77)
        vw, vh = max(2, self.user32.GetSystemMetrics(78)), max(2, self.user32.GetSystemMetrics(79))
        nx = int(round((x - vx) * 65535 / (vw - 1))); ny = int(round((y - vy) * 65535 / (vh - 1)))
        self._send(_MOVE | _ABSOLUTE | _VIRTUALDESK, nx, ny)

    def button(self, down: bool, right: bool = False):
        self._send((_RIGHTDOWN if down else _RIGHTUP) if right else (_LEFTDOWN if down else _LEFTUP))


class _PyAutoGuiBackend:
    def __init__(self):
        import pyautogui
        self.pg = pyautogui; self.pg.PAUSE = 0; self.pg.FAILSAFE = False  # we implement our own corner check

    def screen_size(self): return tuple(int(v) for v in self.pg.size())
    def position(self): return tuple(int(v) for v in self.pg.position())
    def move(self, x, y): self.pg.moveTo(int(x), int(y), _pause=False)

    def button(self, down: bool, right: bool = False):
        b = "right" if right else "left"
        (self.pg.mouseDown if down else self.pg.mouseUp)(button=b, _pause=False)


class MouseDriver:
    def __init__(self, rate_hz: float = 125, follow: float = 0.45, override_px: float = 40,
                 on_failsafe=None, backend=None):
        self.period = 1.0 / max(30.0, float(rate_hz)); self.follow = min(1.0, max(0.05, float(follow)))
        self.override_px = float(override_px); self.on_failsafe = on_failsafe
        self._lock = threading.Lock(); self._target = None; self._want_down = False; self._right = 0; self._left = 0
        self._down = False; self._cur = None; self._last_sent = None; self._override_until = 0.0
        self._running = False; self._thread = None; self.available = True
        self._beat = time.monotonic(); self.watchdog_s = 0.5; self._watchdog_fired = False
        if backend is not None:
            self._b = backend
        else:
            try:
                self._b = _WinBackend() if platform.system() == "Windows" else _PyAutoGuiBackend()
            except Exception as e:  # headless / no display
                log.warning("mouse driver unavailable: %s", e); self._b = None; self.available = False
        atexit.register(self.stop)

    # ------------------------------------------------------------- control API
    def screen_size(self):
        try: return self._b.screen_size() if self._b else (1920, 1080)
        except Exception: return (1920, 1080)

    def start(self):
        if self._running or not self.available: return self
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="air-mouse", daemon=True); self._thread.start()
        return self

    def heartbeat(self):
        """Main loop calls this every frame. If it stops (e.g. Windows is in a modal
        window-move loop because the button was pressed on a title bar), the worker
        releases the button itself so nothing can stay stuck/frozen."""
        self._beat = time.monotonic(); self._watchdog_fired = False

    def set_target(self, pt):
        with self._lock: self._target = None if pt is None else (float(pt[0]), float(pt[1]))

    def set_button(self, down: bool):
        with self._lock: self._want_down = bool(down)

    def right_click(self):
        with self._lock: self._right += 1

    def click(self):
        """One left click at the cursor's current position (hold-to-click in AR apps)."""
        with self._lock: self._left += 1

    def release(self):
        """Stop moving and lift the button (call whenever control is not active)."""
        with self._lock: self._target = None; self._want_down = False; self._right = 0; self._left = 0

    @property
    def button_down(self) -> bool: return self._down

    def position(self):
        """Current OS cursor position (or None)."""
        try: return self._b.position() if self._b else None
        except Exception: return None

    @property
    def overridden(self) -> bool: return time.monotonic() < self._override_until

    def stop(self):
        self.release()
        if self._running:
            self._running = False
            if self._thread is not None: self._thread.join(timeout=1.0)
        self._apply_button(False)

    # ------------------------------------------------------------- worker
    def _apply_button(self, down: bool):
        if self._b is None or down == self._down: return
        try:
            self._b.button(down); self._down = down
        except Exception as e:
            log.warning("mouse button failed: %s", e)

    def _loop(self):
        while self._running:
            t0 = time.perf_counter()
            try:
                self._tick(time.monotonic())
            except Exception as e:  # never let the output thread die silently
                log.warning("air mouse tick failed: %s", e)
            time.sleep(max(0.0, self.period - (time.perf_counter() - t0)))

    def _tick(self, now: float):
        with self._lock:
            target = self._target; want_down = self._want_down; rights = self._right; self._right = 0
            lefts = self._left; self._left = 0
        pos = self._b.position()
        if pos == (0, 0):  # failsafe corner (the air mouse never goes below 2 px)
            self.release(); self._apply_button(False); self._last_sent = None
            if self.on_failsafe: self.on_failsafe()
            return
        if (target is not None or self._down) and time.monotonic() - self._beat > self.watchdog_s:
            if not self._watchdog_fired:
                log.warning("main loop stalled %.1fs: releasing air-mouse button", time.monotonic() - self._beat)
                self._watchdog_fired = True
            self.release(); self._apply_button(False); self._last_sent = None; self._cur = None
            return
        if target is None:
            self._last_sent = None; self._cur = None
        else:
            if self._last_sent is not None and pos is not None and \
                    max(abs(pos[0] - self._last_sent[0]), abs(pos[1] - self._last_sent[1])) > self.override_px:
                # physical mouse moved: yield to the user
                self._override_until = now + 1.0; want_down = False; self._last_sent = None
                with self._lock: self._want_down = False
            if now < self._override_until:
                self._cur = None; want_down = False
            else:
                if self._cur is None: self._cur = list(pos) if pos else [target[0], target[1]]
                self._cur[0] += (target[0] - self._cur[0]) * self.follow
                self._cur[1] += (target[1] - self._cur[1]) * self.follow
                ix, iy = int(round(self._cur[0])), int(round(self._cur[1]))
                if (ix, iy) != self._last_sent:
                    self._b.move(ix, iy); self._last_sent = (ix, iy)
        self._apply_button(want_down)
        if lefts and not self._down and now >= self._override_until:
            self._b.button(True); self._b.button(False)
        for _ in range(min(rights, 2)):
            if now < self._override_until: break
            self._b.button(True, right=True); self._b.button(False, right=True)
