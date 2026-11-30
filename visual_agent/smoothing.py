"""EMA smoothing and debouncing."""
from __future__ import annotations
import numpy as np

class EMA:
    def __init__(self, alpha: float = 0.35):
        self.alpha = float(min(max(alpha, 0.0), 1.0)); self._value = None
    def update(self, value):
        v = np.asarray(value, dtype=float)
        self._value = v.copy() if self._value is None else self.alpha * v + (1 - self.alpha) * self._value
        return self._value
    @property
    def value(self): return self._value
    def reset(self): self._value = None

class PointSmoother(EMA):
    """EMA for a hand-centre / fingertip point (x, y[, z])."""

class GestureDebouncer:
    def __init__(self, stable_frames: int = 5):
        self.stable_frames = max(1, int(stable_frames)); self._candidate = None; self._count = 0; self.stable = None
    def update(self, gesture):
        if gesture == self._candidate: self._count += 1
        else: self._candidate, self._count = gesture, 1
        if self._count >= self.stable_frames: self.stable = gesture
        return self.stable
    def reset(self): self._candidate = None; self._count = 0; self.stable = None
