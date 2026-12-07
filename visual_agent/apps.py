"""Window helpers (Windows): find an app's windows, check whether a window can be seen.

AR app sessions themselves live in ar_app.py.
"""
from __future__ import annotations
import platform


def find_windows(process_name: str) -> list:
    """Visible, titled top-level windows owned by `process_name` (Windows only)."""
    if platform.system() != "Windows": return []
    import ctypes
    from ctypes import wintypes
    from visual_agent.target_window import _proc_name, _win_title
    user32 = ctypes.windll.user32; found = []
    proc = process_name.lower()

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd, _):
        try:
            if user32.IsWindowVisible(hwnd) and user32.GetWindow(hwnd, 4) == 0 and _win_title(hwnd) \
                    and _proc_name(hwnd) == proc:   # GW_OWNER == 0: a real app window, not a popup
                found.append(hwnd)
        except Exception:
            pass
        return True
    user32.EnumWindows(_cb, 0)
    return found


def window_visible(title: str) -> bool:
    """True if any part of the top-level window `title` is actually visible on screen
    (not minimised and not fully covered, e.g. by a maximised Paint). Defaults to True
    when it cannot be determined, so the caller never locks itself out."""
    if platform.system() != "Windows": return True
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, title)
        if not hwnd: return True
        if user32.IsIconic(hwnd) or not user32.IsWindowVisible(hwnd): return False
        r = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(r)): return True
        w, h = r.right - r.left, r.bottom - r.top
        for fx, fy in ((0.5, 0.5), (0.25, 0.3), (0.75, 0.3), (0.25, 0.75), (0.75, 0.75)):
            pt = wintypes.POINT(int(r.left + w * fx), int(r.top + h * fy))
            hit = user32.WindowFromPoint(pt)
            if hit and user32.GetAncestor(hit, 2) == hwnd:   # GA_ROOT
                return True
        return False
    except Exception:
        return True
