"""Safe desktop actions via PyAutoGUI. No typing, shell, deletion, or passwords."""
from __future__ import annotations
import logging, platform, time
log=logging.getLogger("visual_agent")

class ActionExecutor:
    def __init__(self, enable_scroll=True, enable_click=False, enable_app_launcher=False,
                 cooldown_ms=300, failsafe=True, on_failsafe=None, scroll_cooldown_ms=80):
        self.enable_scroll=enable_scroll; self.enable_click=enable_click; self.enable_app_launcher=enable_app_launcher
        self.cooldown=cooldown_ms/1000.0; self.scroll_cooldown=scroll_cooldown_ms/1000.0; self.on_failsafe=on_failsafe; self._last={}
        try:
            import pyautogui
            self._pg=pyautogui; self._pg.FAILSAFE=bool(failsafe); self._pg.PAUSE=0
        except Exception as e:  # headless / no display in tests
            log.warning("pyautogui unavailable, actions disabled: %s", e); self._pg=None
    def _ready(self, name, can_act, cooldown=None):
        if not can_act or self._pg is None: return False
        now=time.monotonic()
        if now-self._last.get(name,0) < (self.cooldown if cooldown is None else cooldown): return False
        self._last[name]=now; return True
    def _guard(self, fn):
        try: return fn()
        except Exception as e:
            # PyAutoGUI FailSafeException: mouse in top-left corner
            if type(e).__name__=="FailSafeException":
                log.warning("PyAutoGUI failsafe triggered; pausing")
                if self.on_failsafe: self.on_failsafe()
            else: log.warning("action failed: %s", e)
            return False
    def scroll(self, units, can_act, force=False) -> bool:
        """force=True skips the rate limit (air-mouse scroll already meters notches by hand travel)."""
        if not self.enable_scroll or not units: return False
        if not self._ready("scroll",can_act,0.0 if force else self.scroll_cooldown): return False
        units=int(units)
        if platform.system()=="Windows":
            def win_scroll():
                # pyautogui 0.9.54 on Windows sends dwData=clicks instead of clicks*120,
                # so apps ignore it. Send a real wheel delta (120 per notch) via ctypes.
                if self._pg is not None and tuple(self._pg.position())==(0,0):
                    log.warning("Mouse in top-left corner (failsafe); pausing")
                    if self.on_failsafe: self.on_failsafe()
                    return False
                import ctypes
                ctypes.windll.user32.mouse_event(0x0800, 0, 0, units*120, 0)
                return True
            try:
                return bool(win_scroll())
            except Exception as e:
                log.warning("windows scroll failed: %s", e); return False
        return self._guard(lambda: (self._pg.scroll(units), True)[1])
    def screen_size(self):
        try: return tuple(self._pg.size()) if self._pg else (1920,1080)
        except Exception: return (1920,1080)
    def move_mouse(self, x, y, can_act) -> bool:
        """Move the cursor (air mouse). Clamped away from the (0,0) failsafe corner."""
        if not can_act or self._pg is None: return False
        return self._guard(lambda: (self._pg.moveTo(max(2,int(x)), max(2,int(y))), True)[1])
    def click(self, can_act) -> bool:
        if not self.enable_click or not self._ready("click",can_act): return False
        return self._guard(lambda: (self._pg.click(), True)[1])
    _KEYS={"pageup","pagedown","home","end","volumeup","volumedown"}
    _VK={"pageup":0x21,"pagedown":0x22,"end":0x23,"home":0x24,"volumedown":0xAE,"volumeup":0xAF,
         "browser_back":0xA6,"browser_forward":0xA7}
    def press_key(self, key, can_act) -> bool:
        """Whitelisted navigation/volume keys only. No typing."""
        if key in ("browser_back","browser_forward"):
            if platform.system()!="Windows": return self.hotkey(("alt","left" if key=="browser_back" else "right"), can_act)
        elif key not in self._KEYS: return False
        if not self._ready(f"key:{key}",can_act): return False
        if platform.system()=="Windows":
            try:
                if self._pg is not None and tuple(self._pg.position())==(0,0):
                    log.warning("Mouse in top-left corner (failsafe); pausing")
                    if self.on_failsafe: self.on_failsafe()
                    return False
                import ctypes
                vk=self._VK[key]
                ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
                ctypes.windll.user32.keybd_event(vk, 0, 0x0002, 0)
                return True
            except Exception as e:
                log.warning("windows key send failed: %s", e); return False
        return self._guard(lambda: (self._pg.press(key), True)[1])
    def hotkey(self, keys, can_act) -> bool:
        allowed={("alt","left"),("alt","right"),("command","space")}
        if tuple(keys) not in allowed or not self._ready("hotkey:"+"+".join(keys),can_act): return False
        return self._guard(lambda: (self._pg.hotkey(*keys), True)[1])
    def open_app_launcher(self, can_act) -> bool:
        if not self.enable_app_launcher or not self._ready("launcher",can_act): return False
        system=platform.system()
        def go():
            if system=="Windows": self._pg.press("win")
            elif system=="Darwin": self._pg.hotkey("command","space")
            else: self._pg.press("win")
            return True
        return self._guard(go)
