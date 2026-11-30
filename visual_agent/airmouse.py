"""Air-mouse mapping: fingertip (normalised) -> screen pixels."""
from __future__ import annotations

class AirMouseMapper:
    def __init__(self, screen_width=1920, screen_height=1080, margin=0.15, dead_zone_px=4):
        self.w=int(screen_width); self.h=int(screen_height); self.margin=float(margin); self.dead=float(dead_zone_px)
        self._last=None
    def map(self, x: float, y: float):
        m=self.margin
        nx=(float(x)-m)/max(1e-6,(1-2*m)); ny=(float(y)-m)/max(1e-6,(1-2*m))
        px=int(max(2, min(self.w-2, nx*(self.w-1)))); py=int(max(2, min(self.h-2, ny*(self.h-1))))
        if self._last is not None and abs(px-self._last[0])<self.dead and abs(py-self._last[1])<self.dead:
            return None  # inside dead-zone: hold still
        self._last=(px,py); return (px,py)
    def reset(self): self._last=None
