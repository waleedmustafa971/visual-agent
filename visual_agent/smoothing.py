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


class OneEuroFilter:
    """One Euro filter (Casiez et al. 2012): adaptive low-pass for pointer input.

    Slow movement -> low cutoff -> jitter is removed (cursor holds still);
    fast movement -> cutoff rises with speed -> little lag. Far better for an
    air mouse than a fixed EMA, which is either jittery or laggy.
    min_cutoff: Hz, lower = smoother at rest. beta: speed coefficient, higher = less lag.
    Units of beta depend on the signal units (here: screen pixels).
    """
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff); self.beta = float(beta); self.d_cutoff = float(d_cutoff)
        self._x = None; self._dx = None; self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def update(self, value, t: float):
        x = np.asarray(value, dtype=float)
        if self._x is None or self._t is None or t <= self._t:
            if self._x is None or self._t is None:
                self._x = x.copy(); self._dx = np.zeros_like(x); self._t = t
            return self._x
        dt = t - self._t; self._t = t
        if dt > 0.5:  # long gap (hand was lost): restart instead of gliding from a stale point
            self._x = x.copy(); self._dx = np.zeros_like(x); return self._x
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        return self._x

    @property
    def value(self): return self._x

    def reset(self): self._x = None; self._dx = None; self._t = None
