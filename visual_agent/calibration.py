"""Practice-mode calibration: measure the user, then tune thresholds."""
from __future__ import annotations
import statistics

def _clamp(v, lo, hi): return max(lo, min(hi, float(v)))

class CalibrationTracker:
    def __init__(self):
        self.face_areas=[]; self.pinch_ratios=[]
    def add_face(self, area_ratio: float):
        if area_ratio and area_ratio>0: self.face_areas.append(float(area_ratio))
    def add_pinch(self, ratio: float):
        if ratio and ratio>0: self.pinch_ratios.append(float(ratio))
    @property
    def ready(self) -> bool: return len(self.face_areas)>=20
    def recommendations(self) -> dict:
        rec={}
        if len(self.face_areas)>=20:
            rec["min_face_area_ratio"]=round(_clamp(statistics.median(self.face_areas)*0.65, 0.02, 0.10), 4)
        if len(self.pinch_ratios)>=30:
            ordered=sorted(self.pinch_ratios); p10=ordered[int(0.10*(len(ordered)-1))]
            rec["pinch_threshold"]=round(_clamp(p10*1.4, 0.15, 0.40), 3)
        return rec
    def summary(self) -> str:
        face = f"{statistics.median(self.face_areas):.3f}" if self.face_areas else "-"
        return f"face samples={len(self.face_areas)} median area={face} pinch samples={len(self.pinch_ratios)}"
