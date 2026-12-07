"""Real Windows apps as floating AR windows inside the camera view (Windows only).

How it works (why each piece exists):
  * The app's real window is captured continuously with PrintWindow(PW_RENDERFULLCONTENT)
    on a background thread and drawn into a panel inside the camera view, under your hand.
  * Modern apps (WinUI, e.g. Windows 11 Paint) ignore posted mouse messages, so input
    must be real mouse input. The real window is therefore placed *exactly behind the
    panel* on screen (same position, same size), and the camera preview is made
    always-on-top and click-through while an app is open. A pinch on the panel moves the
    real cursor there and presses the real button: the click lands on the same pixel of
    the real app, underneath. The app is also made topmost (still under the preview) so
    no other window can come between and swallow the click.
  * The cursor is clamped to the panel so a pinch can never click a hidden window that
    happens to sit behind another part of the preview.
  * Any open window can be taken into AR (WindowCatalog + the AR panel's window picker); its
    original position / maximised state is saved and restored when the session ends.
"""
from __future__ import annotations
import ctypes, logging, os, platform, subprocess, threading, time
import numpy as np

log = logging.getLogger("visual_agent")

APPS = {
    "paint": {"label": "Windows Paint", "process": "mspaint.exe",
              "launch": (["mspaint.exe"], ["explorer.exe", r"shell:AppsFolder\Microsoft.Paint_8wekyb3d8bbwe!App"])},
}

PANEL = (0.04, 0.13, 0.96, 0.97)      # app panel inside the camera view (normalised display coords)
CLOSE_BUTTON = (0.88, 0.015, 0.985, 0.115)

GWL_EXSTYLE = -20
WS_EX_LAYERED, WS_EX_TRANSPARENT = 0x80000, 0x20
LWA_ALPHA = 0x2
SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE, SWP_SHOWWINDOW, SWP_FRAMECHANGED = 0x1, 0x2, 0x10, 0x40, 0x20
HWND_TOPMOST, HWND_NOTOPMOST = -1, -2


# ---------------------------------------------------------------------- pure geometry (unit-tested)
def panel_screen_rect(origin, size, panel=PANEL):
    """Screen rectangle (x0, y0, x1, y1) of the panel, given where the displayed camera image
    sits on screen (origin = its top-left, size = (w, h) in screen pixels)."""
    ox, oy = origin; w, h = size; x0, y0, x1, y1 = panel
    return (int(round(ox + x0 * w)), int(round(oy + y0 * h)), int(round(ox + x1 * w)), int(round(oy + y1 * h)))


def mapping_region(origin, size, screen):
    """Air-mouse region so that a camera point (u, v) maps to the screen pixel where it is
    displayed: screen = origin + (u, v) * size. AirMouseMapper maps region -> [0, screen]."""
    ox, oy = origin; w, h = size; sw, sh = screen
    rx0 = -ox / w; ry0 = -oy / h
    return (rx0, ry0, rx0 + sw / w, ry0 + sh / h)


def clamp_point(pt, rect, inset=2):
    x0, y0, x1, y1 = rect
    return (int(min(x1 - inset, max(x0 + inset, pt[0]))), int(min(y1 - inset, max(y0 + inset, pt[1]))))


def placement(rect, insets):
    """SetWindowPos (x, y, w, h) that makes the *visible* frame of a window exactly `rect`.
    insets = invisible resize borders (left, top, right, bottom) around the visible frame."""
    x0, y0, x1, y1 = rect; l, t, r, b = insets
    return (x0 - l, y0 - t, (x1 - x0) + l + r, (y1 - y0) + t + b)


class DwellClicker:
    """Hold-to-click, like the AR panel buttons: point and keep the cursor still for `dwell_s`
    -> one click. The cursor is pinned to the spot once you settle, so the click lands exactly
    under the ring; moving more than `radius_px` cancels. After a click you must move away
    (`rearm_px`) before the next one, so resting on a button never repeats it."""
    def __init__(self, dwell_s: float = 0.7, radius_px: float = 22, settle_s: float = 0.15, rearm_px: float = 35):
        self.dwell_s = float(dwell_s); self.radius = float(radius_px); self.settle_s = float(settle_s)
        self.rearm = float(rearm_px); self.reset()

    def reset(self):
        self.anchor = None; self.since = 0.0; self.spent = False; self.progress = 0.0

    def update(self, pt, active: bool, now: float):
        """Returns (cursor target, clicked now?). `progress` (0..1) is for the ring."""
        if pt is None or not active:
            self.reset(); return pt, False
        p = np.asarray(pt, dtype=float)
        if self.anchor is None:
            self.anchor = p; self.since = now; self.progress = 0.0; return pt, False
        d = float(np.linalg.norm(p - self.anchor))
        if self.spent:
            if d > self.rearm: self.spent = False; self.anchor = p; self.since = now
            self.progress = 0.0; return pt, False
        if d > self.radius:
            self.anchor = p; self.since = now; self.progress = 0.0; return pt, False
        held = now - self.since
        self.progress = min(1.0, held / max(1e-3, self.dwell_s))
        pinned = (int(round(self.anchor[0])), int(round(self.anchor[1])))
        if held >= self.dwell_s:
            self.spent = True; self.progress = 1.0; return pinned, True
        return (pinned if held >= self.settle_s else pt), False


# ---------------------------------------------------------------------- Win32
_api_cache = None


def _api():
    global _api_cache
    if _api_cache is None:
        from ctypes import wintypes
        V = ctypes.c_void_p
        u = ctypes.windll.user32; g = ctypes.windll.gdi32; dwm = ctypes.windll.dwmapi
        # physical pixels everywhere (the mouse driver does the same). Without it, on a scaled display
        # (e.g. 150%) window rects, DWM frame bounds and captures disagree and the app lands off the panel.
        try: u.SetProcessDPIAware()
        except Exception: pass
        u.PrintWindow.argtypes = [wintypes.HWND, V, wintypes.UINT]
        u.GetWindowDC.restype = V; u.GetWindowDC.argtypes = [wintypes.HWND]
        u.ReleaseDC.argtypes = [wintypes.HWND, V]
        u.SetWindowPos.argtypes = [wintypes.HWND, V, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT]
        g.CreateCompatibleDC.restype = V; g.CreateCompatibleDC.argtypes = [V]
        g.CreateCompatibleBitmap.restype = V; g.CreateCompatibleBitmap.argtypes = [V, ctypes.c_int, ctypes.c_int]
        g.SelectObject.restype = V; g.SelectObject.argtypes = [V, V]
        g.GetDIBits.argtypes = [V, V, wintypes.UINT, wintypes.UINT, V, V, wintypes.UINT]
        g.DeleteObject.argtypes = [V]; g.DeleteDC.argtypes = [V]
        _api_cache = (u, g, dwm, wintypes)
    return _api_cache


def _rect(hwnd):
    u, _, _, wt = _api(); r = wt.RECT(); u.GetWindowRect(hwnd, ctypes.byref(r))
    return (r.left, r.top, r.right, r.bottom)


def frame_insets(hwnd):
    """Invisible borders between GetWindowRect and the visible (DWM) frame."""
    u, _, dwm, wt = _api()
    wr = _rect(hwnd); fb = wt.RECT()
    if dwm.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(fb), ctypes.sizeof(fb)) != 0:   # DWMWA_EXTENDED_FRAME_BOUNDS
        return (0, 0, 0, 0)
    return (fb.left - wr[0], fb.top - wr[1], wr[2] - fb.right, wr[3] - fb.bottom)


def visible_rect(hwnd):
    x0, y0, x1, y1 = _rect(hwnd); l, t, r, b = frame_insets(hwnd)
    return (x0 + l, y0 + t, x1 - r, y1 - b)


def capture_window(hwnd):
    """BGR image of the window's visible frame, also when it is covered or off-screen."""
    u, g, _, wt = _api()
    x0, y0, x1, y1 = _rect(hwnd); w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0: return None
    hdc = u.GetWindowDC(hwnd); mdc = g.CreateCompatibleDC(hdc); bmp = g.CreateCompatibleBitmap(hdc, w, h)
    try:
        g.SelectObject(mdc, bmp)
        if not u.PrintWindow(hwnd, mdc, 2): return None   # PW_RENDERFULLCONTENT

        class BIH(ctypes.Structure):
            _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                        ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                        ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                        ("biClrImportant", wt.DWORD)]
        bih = BIH(ctypes.sizeof(BIH), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        buf = np.empty((h, w, 4), np.uint8)
        if not g.GetDIBits(mdc, bmp, 0, h, buf.ctypes.data, ctypes.byref(bih), 0): return None
    finally:
        g.DeleteObject(bmp); g.DeleteDC(mdc); u.ReleaseDC(hwnd, hdc)
    l, t, r, b = frame_insets(hwnd)
    return buf[t:h - b if b else h, l:w - r if r else w, :3].copy()


def set_topmost(hwnd, on: bool):
    u, _, _, _ = _api()
    u.SetWindowPos(hwnd, ctypes.c_void_p(HWND_TOPMOST if on else HWND_NOTOPMOST), 0, 0, 0, 0,
                   SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)


def place_window(hwnd, rect, topmost=True):
    u, _, _, _ = _api()
    if u.IsIconic(hwnd) or u.IsZoomed(hwnd): u.ShowWindow(hwnd, 4)   # SW_SHOWNOACTIVATE (restore, no focus)
    x, y, w, h = placement(rect, frame_insets(hwnd))
    u.SetWindowPos(hwnd, ctypes.c_void_p(HWND_TOPMOST if topmost else 0), x, y, w, h, SWP_NOACTIVATE | SWP_SHOWWINDOW)
    # the app may enforce a minimum size or re-apply its own; re-measure insets once it settled
    x2, y2, w2, h2 = placement(rect, frame_insets(hwnd))
    if (x2, y2, w2, h2) != (x, y, w, h):
        u.SetWindowPos(hwnd, ctypes.c_void_p(HWND_TOPMOST if topmost else 0), x2, y2, w2, h2, SWP_NOACTIVATE)


def image_rect_on_screen(title):
    """Screen rect of the pixels of an OpenCV window (its image child; falls back to the client
    area). Returns ((x, y), (w, h), top_hwnd) or None."""
    if platform.system() != "Windows": return None
    u, _, _, wt = _api()
    top = u.FindWindowW(None, title)
    if not top: return None
    kids = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def _cb(h, _):
        x0, y0, x1, y1 = _rect(h); kids.append(((x1 - x0) * (y1 - y0), (x0, y0, x1, y1))); return True
    u.EnumChildWindows(top, _cb, 0)
    if kids:
        _, (x0, y0, x1, y1) = max(kids)
        return (x0, y0), (x1 - x0, y1 - y0), top
    r = wt.RECT(); u.GetClientRect(top, ctypes.byref(r)); p = wt.POINT(0, 0); u.ClientToScreen(top, ctypes.byref(p))
    return (p.x, p.y), (r.right, r.bottom), top


def set_click_through(hwnd, on: bool):
    """Topmost + click-through (opaque) while an AR app is open; normal window otherwise."""
    u, _, _, _ = _api()
    ex = u.GetWindowLongW(hwnd, GWL_EXSTYLE)
    ex = (ex | WS_EX_LAYERED | WS_EX_TRANSPARENT) if on else (ex & ~(WS_EX_LAYERED | WS_EX_TRANSPARENT))
    u.SetWindowLongW(hwnd, GWL_EXSTYLE, ex)
    if on: u.SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA)
    u.SetWindowPos(hwnd, ctypes.c_void_p(HWND_TOPMOST if on else HWND_NOTOPMOST), 0, 0, 0, 0,
                   SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED)


SKIP_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Windows.UI.Core.CoreWindow"}


def list_windows(min_w: int = 160, min_h: int = 100) -> list:
    """Open app windows that can be taken into AR, front-most first:
    [(hwnd, title, process, minimised)]. Skips our own windows, hidden / cloaked (e.g. suspended
    Store apps, other virtual desktops), tool windows, the desktop and the taskbar."""
    if platform.system() != "Windows": return []
    from visual_agent.target_window import _proc_name, _win_title
    u, _, dwm, wt = _api(); me = os.getpid(); found = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def _cb(h, _):
        try:
            if not u.IsWindowVisible(h) or u.GetWindow(h, 4): return True          # hidden / owned popup
            if u.GetWindowLongW(h, GWL_EXSTYLE) & 0x80: return True                 # WS_EX_TOOLWINDOW
            cloaked = ctypes.c_int(0)
            dwm.DwmGetWindowAttribute(h, 14, ctypes.byref(cloaked), 4)              # DWMWA_CLOAKED
            if cloaked.value: return True
            pid = wt.DWORD(); u.GetWindowThreadProcessId(h, ctypes.byref(pid))
            if pid.value == me: return True                                         # our preview / pill
            cls = ctypes.create_unicode_buffer(256); u.GetClassNameW(h, cls, 256)
            if cls.value in SKIP_CLASSES: return True
            title = _win_title(h)
            if not title: return True
            iconic = bool(u.IsIconic(h))
            if not iconic:
                x0, y0, x1, y1 = _rect(h)
                if x1 - x0 < min_w or y1 - y0 < min_h: return True
            found.append((int(h), title, _proc_name(h), iconic))
        except Exception:
            pass
        return True
    u.EnumWindows(_cb, 0)
    return found


class _WINDOWPLACEMENT(ctypes.Structure):
    from ctypes import wintypes as _wt
    _fields_ = [("length", _wt.UINT), ("flags", _wt.UINT), ("showCmd", _wt.UINT),
                ("ptMinPosition", _wt.POINT), ("ptMaxPosition", _wt.POINT), ("rcNormalPosition", _wt.RECT)]


def get_placement(hwnd):
    u, _, _, _ = _api(); wp = _WINDOWPLACEMENT(); wp.length = ctypes.sizeof(wp)
    return wp if u.GetWindowPlacement(hwnd, ctypes.byref(wp)) else None


def restore_placement(hwnd, wp):
    """Put a window back exactly as it was (position, size, maximised / minimised)."""
    u, _, _, _ = _api()
    set_topmost(hwnd, False)
    if wp is not None: u.SetWindowPlacement(hwnd, ctypes.byref(wp))


class WindowCatalog:
    """Background list of open windows with small live thumbnails, for the AR window picker.
    Runs only while the picker is open; captures one window per tick (round-robin) so it
    never competes with the camera loop."""
    def __init__(self, thumb_w: int = 320, tick_s: float = 0.12, refresh_s: float = 1.5):
        self.thumb_w = int(thumb_w); self.tick_s = float(tick_s); self.refresh_s = float(refresh_s)
        self._items = []; self._thumbs = {}; self._lock = threading.Lock()
        self._running = False; self._thread = None

    def start(self):
        if platform.system() == "Windows" and not self._running:
            self._running = True
            self._thread = threading.Thread(target=self._run, name="ar-window-catalog", daemon=True); self._thread.start()
        return self

    def stop(self):
        self._running = False
        if self._thread is not None: self._thread.join(timeout=1.5)

    @property
    def items(self) -> list:
        """[(hwnd, title, process, thumbnail or None)]"""
        with self._lock:
            return [(h, t, p, self._thumbs.get(h)) for h, t, p, _ in self._items]

    def _run(self):
        import cv2
        last_list = 0.0; i = 0
        while self._running:
            now = time.monotonic()
            try:
                if now - last_list >= self.refresh_s:
                    last_list = now; items = list_windows()
                    with self._lock:
                        self._items = items
                        alive = {h for h, *_ in items}
                        self._thumbs = {h: t for h, t in self._thumbs.items() if h in alive}
                with self._lock: items = list(self._items)
                if items:
                    h, _, _, iconic = items[i % len(items)]; i += 1
                    if not iconic:
                        img = capture_window(h)
                        if img is not None and img.size:
                            th = max(1, int(img.shape[0] * self.thumb_w / img.shape[1]))
                            small = cv2.resize(img, (self.thumb_w, th), interpolation=cv2.INTER_AREA)
                            with self._lock: self._thumbs[h] = small
            except Exception as e:
                log.debug("window catalog: %s", e)
            time.sleep(self.tick_s)


# ---------------------------------------------------------------------- session
MAX_CAPTURE_DUTY = 3.5   # wait at least 3.5x the capture time between captures (expensive windows update slower)

class ARAppSession:
    """One app opened in AR: finds or launches it (key) or adopts an open window (hwnd), keeps a
    fresh capture, keeps its window exactly behind the panel, and puts it back when done."""
    def __init__(self, key: str | None = None, fps: float = 20.0, hwnd: int | None = None, label: str | None = None):
        self.key = key; self.spec = APPS.get(key) if key else None
        self.label = label or (self.spec["label"] if self.spec else "Window")
        self.period = 1.0 / max(5.0, float(fps))
        self.hwnd = hwnd; self.state = "starting"   # starting | ready | closed | failed
        self.reason = ""; self._saved = None        # failure reason; original placement (restored on stop)
        self._cost = None                           # smoothed seconds per capture of this window
        self._img = None; self._lock = threading.Lock(); self._running = False; self._thread = None
        self._target = None; self.placed = None
        self.actual = None   # visible frame after placement (apps may refuse to be smaller than a minimum size)

    def start(self):
        if platform.system() != "Windows":
            self.state = "failed"; return self
        self._running = True
        self._thread = threading.Thread(target=self._run, name=f"ar-app-{self.key or self.hwnd}", daemon=True); self._thread.start()
        return self

    @property
    def image(self):
        with self._lock: return self._img

    def place(self, rect):
        """Ask for the visible frame to sit exactly at `rect` (screen px). Applied by the worker."""
        with self._lock: self._target = tuple(int(v) for v in rect)

    def _find_or_launch(self):
        from visual_agent.apps import find_windows
        proc = self.spec["process"]
        existing = find_windows(proc)
        if existing:
            log.info("AR app: using the open %s window", self.label); return existing[0]
        for cmd in self.spec["launch"]:
            try:
                subprocess.Popen(cmd, close_fds=True); break
            except OSError as e:
                log.info("AR app: launch via %s failed: %s", cmd[0], e)
        else:
            return None
        log.info("AR app: launching %s", self.label)
        end = time.monotonic() + 15.0
        while self._running and time.monotonic() < end:
            wins = find_windows(proc)
            if wins:
                time.sleep(0.6)   # let the app finish its first layout before we move it
                return wins[0]
            time.sleep(0.2)
        return None

    def _run(self):
        u, _, _, _ = _api()
        try:
            if not self.hwnd: self.hwnd = self._find_or_launch()
            if not self.hwnd or not u.IsWindow(self.hwnd):
                self.state = "failed"; self.reason = f"{self.label} did not open"; log.warning("AR app: %s", self.reason); return
            self._saved = get_placement(self.hwnd)
            self.state = "ready"; last_check = 0.0; misplaced = 0
            while self._running:
                t0 = time.perf_counter()
                if not u.IsWindow(self.hwnd):
                    self.state = "closed"; log.info("AR app: %s was closed", self.label); return
                with self._lock: target = self._target
                # keep the real window exactly behind the panel (apps sometimes resize themselves)
                if target is not None and (target != self.placed or t0 - last_check >= 1.0):
                    last_check = t0
                    if target != self.placed or visible_rect(self.hwnd) != target:
                        place_window(self.hwnd, target, topmost=True); self.actual = visible_rect(self.hwnd)
                        # windows of elevated (administrator) apps cannot be moved or clicked from here
                        if abs(self.actual[0] - target[0]) > 6 or abs(self.actual[1] - target[1]) > 6:
                            misplaced += 1
                            if misplaced >= 3:
                                self.state = "failed"
                                self.reason = f"can't control {self.label} (it may be running as administrator)"
                                log.warning("AR app: %s", self.reason); return
                        else:
                            misplaced = 0
                        if self.placed is None:
                            log.info("AR app: %s placed at %s (visible %s)", self.label, target, visible_rect(self.hwnd))
                        self.placed = target
                tc = time.perf_counter()
                img = capture_window(self.hwnd)
                cost = time.perf_counter() - tc
                self._cost = cost if self._cost is None else 0.8 * self._cost + 0.2 * cost
                if img is not None:
                    with self._lock: self._img = img
                # Paint captures in ~8 ms, Chrome / Terminal / Explorer in 25-60 ms, Excel ~240 ms. Keep the
                # capture under ~30 % of the time so it never starves the camera + hand-tracking loop.
                period = max(self.period, self._cost * MAX_CAPTURE_DUTY)
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
        except Exception as e:
            self.state = "failed"; log.warning("AR app worker failed: %s", e)

    def stop(self):
        self._running = False
        if self._thread is not None: self._thread.join(timeout=2.0)
        if self.hwnd and platform.system() == "Windows":
            try:
                u, _, _, _ = _api()
                if u.IsWindow(self.hwnd): restore_placement(self.hwnd, self._saved)
            except Exception: pass
