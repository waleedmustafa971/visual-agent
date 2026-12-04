"""Which window will receive scroll (under mouse) vs keys (focused)?

Scroll/wheel events go to the window under the cursor; keyboard events go to
the focused window. This module names both so the HUD can warn the user.
Windows implementation via ctypes; other OSes return empty titles.
"""
from __future__ import annotations
from dataclasses import dataclass
import platform

def truncate_title(title: str, limit: int = 30) -> str:
    title=(title or "").strip()
    return title if len(title)<=limit else title[:limit-1]+"~"

def is_visual_agent(title: str) -> bool:
    return "Visual Agent" in (title or "")

@dataclass
class TargetInfo:
    focused: str=""; hovered: str=""; focused_process: str=""; focused_full: str=""

def app_matches(info: "TargetInfo", processes=(), titles=()) -> bool:
    """True if the focused process name equals one of `processes`, or the full window
    title contains one of `titles` (case-insensitive). Process names are preferred:
    a title match on a word like "paint" would also hit browser tabs."""
    if info is None: return False
    proc=(info.focused_process or "").lower(); title=(info.focused_full or info.focused or "").lower()
    if proc and any(proc==str(p).lower().strip() for p in (processes or []) if str(p).strip()): return True
    return any(str(t).lower() in title for t in (titles or []) if str(t).strip())

def _proc_name(hwnd) -> str:
    import ctypes, os
    from ctypes import wintypes
    pid=wintypes.DWORD(); ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    h=ctypes.windll.kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h: return ""
    try:
        buf=ctypes.create_unicode_buffer(520); size=wintypes.DWORD(520)
        ok=ctypes.windll.kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size))
        return os.path.basename(buf.value).lower() if ok else ""
    finally:
        ctypes.windll.kernel32.CloseHandle(h)

def _win_title(hwnd) -> str:
    import ctypes
    n=ctypes.windll.user32.GetWindowTextLengthW(hwnd)
    if n<=0: return ""
    buf=ctypes.create_unicode_buffer(n+1)
    ctypes.windll.user32.GetWindowTextW(hwnd, buf, n+1)
    return buf.value

def get_target_info() -> TargetInfo:
    if platform.system()!="Windows": return TargetInfo()
    try:
        import ctypes
        fg=ctypes.windll.user32.GetForegroundWindow()
        import ctypes.wintypes as wt
        point=wt.POINT(); ctypes.windll.user32.GetCursorPos(ctypes.byref(point))
        hov=ctypes.windll.user32.WindowFromPoint(point)
        full=_win_title(fg)
        try: proc=_proc_name(fg)
        except Exception: proc=""
        return TargetInfo(truncate_title(full), truncate_title(_win_title(hov)), proc, full)
    except Exception:
        return TargetInfo()
