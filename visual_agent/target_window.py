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
    focused: str=""; hovered: str=""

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
        pt=ctypes.wintypes.POINT() if hasattr(ctypes,"wintypes") else None
        import ctypes.wintypes as wt
        point=wt.POINT(); ctypes.windll.user32.GetCursorPos(ctypes.byref(point))
        hov=ctypes.windll.user32.WindowFromPoint(point)
        return TargetInfo(truncate_title(_win_title(fg)), truncate_title(_win_title(hov)))
    except Exception:
        return TargetInfo()
