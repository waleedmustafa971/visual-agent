"""Small always-on-top, click-through status pill (so you can see the agent's
state while working in Paint or any other app; the camera preview is usually
hidden behind it).

Runs its own Tk event loop in a background thread; all Tk calls stay on that
thread. Clicks pass straight through it (WS_EX_TRANSPARENT), it never takes
focus, and its title deliberately does not contain "Visual Agent" so the
air-mouse "no clicks on our own window" guard does not trigger over it.
"""
from __future__ import annotations
import logging, platform, threading

log = logging.getLogger("visual_agent")

COLORS = {"on": "#1e8e3e", "draw": "#8e24aa", "off": "#e37400", "paused": "#c5221f", "camera": "#c5221f"}


def status_text(state: str, gate_reason: str = "", air_on: bool = False, mode: str = "mouse",
                motion: str = "relative", air_status: str = "", camera_ok: bool = True, toggle_hint: str = ""):
    """Pure helper -> (text, color key). Unit-tested."""
    if not camera_ok: return "CAMERA RECONNECTING...", "camera"
    if state == "CONTROL_ACTIVE":
        if not air_on: return "ON  ·  gestures", "on"
        if mode == "draw": return f"ON  ·  DRAW  ·  {air_status.replace('DRAW: ', '') or 'ready'}", "draw"
        kind = "TRACKPAD" if motion == "relative" else "BOX"
        return f"ON  ·  {kind}  ·  {air_status or 'show hand'}", "on"
    if state == "PAUSED":
        return f"PAUSED  ·  {gate_reason.split(' - ')[0].title() if gate_reason else 'press p / Ctrl+Alt+Esc'}", "paused"
    if state == "ERROR": return "ERROR - see preview window", "paused"
    return f"OFF  ·  {toggle_hint}", "off"


class StatusOverlay:
    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled) and platform.system() == "Windows"
        self._text = "starting..."; self._color = "off"; self._visible = True
        self._lock = threading.Lock(); self._stop = False; self._thread = None

    def start(self):
        if self.enabled and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="status-overlay", daemon=True); self._thread.start()
        return self

    def update(self, text: str, color: str):
        with self._lock: self._text, self._color = text, color

    def set_visible(self, visible: bool):
        with self._lock: self._visible = bool(visible)

    def toggle(self):
        with self._lock: self._visible = not self._visible
        return self._visible

    def stop(self):
        self._stop = True
        if self._thread is not None: self._thread.join(timeout=3.0)

    def _run(self):
        try:
            import ctypes, tkinter as tk
            root = tk.Tk(); root.title("VA status"); root.overrideredirect(True)
            root.attributes("-topmost", True); root.attributes("-alpha", 0.88)
            label = tk.Label(root, text=self._text, fg="white", bg=COLORS["off"], font=("Segoe UI", 11, "bold"), padx=14, pady=4)
            label.pack()
            root.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
            GWL_EXSTYLE = -20
            ex = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            # layered + transparent (click-through) + toolwindow (no taskbar) + noactivate (never steals focus)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex | 0x80000 | 0x20 | 0x80 | 0x08000000)
            shown = [True]

            def tick():
                if self._stop:
                    root.destroy(); return
                with self._lock: text, color, visible = self._text, self._color, self._visible
                if visible != shown[0]:
                    (root.deiconify if visible else root.withdraw)(); shown[0] = visible
                if label.cget("text") != text or label.cget("bg") != COLORS.get(color, COLORS["off"]):
                    label.config(text=text, bg=COLORS.get(color, COLORS["off"]))
                    root.update_idletasks()
                    sw = root.winfo_screenwidth(); w = root.winfo_reqwidth()
                    root.geometry(f"+{(sw - w) // 2}+6")
                root.after(100, tick)
            root.after(0, tick); root.mainloop()
            # Tk objects must be freed on *this* thread; if the garbage collector frees them
            # on the main thread at exit, Tcl aborts ("Tcl_AsyncDelete ... wrong thread").
            tick = label = root = None  # drop refs here, then collect on this thread
            import gc; gc.collect()
        except Exception as e:
            log.warning("status overlay unavailable: %s", e)
