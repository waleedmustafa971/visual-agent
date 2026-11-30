"""Explicit control state machine."""
from __future__ import annotations
from enum import Enum

class State(str, Enum):
    IDLE="IDLE"; FACE_GATED="FACE_GATED"; CONTROL_ACTIVE="CONTROL_ACTIVE"; PAUSED="PAUSED"; ERROR="ERROR"

class VisualAgentStateMachine:
    def __init__(self, resume_window_seconds=5.0):
        self.state=State.IDLE; self.manual_pause=False
        self.resume_window_seconds=float(resume_window_seconds); self._resume_active_until=None
    @property
    def can_act(self) -> bool: return self.state==State.CONTROL_ACTIVE
    def on_face_stable(self, now=None):
        if self.state==State.PAUSED and not self.manual_pause and now is not None and self._resume_active_until is not None and now<=self._resume_active_until:
            self.state=State.CONTROL_ACTIVE; self._resume_active_until=None; return
        if self.state in (State.IDLE, State.FACE_GATED) and not self.manual_pause: self.state=State.FACE_GATED
        elif self.state==State.PAUSED and not self.manual_pause: self.state=State.FACE_GATED
    def on_face_lost(self, now=None):
        if self.state==State.CONTROL_ACTIVE and now is not None:
            self._resume_active_until=now+self.resume_window_seconds
        if self.state!=State.ERROR: self.state=State.PAUSED
    def toggle_control(self):
        if self.state==State.FACE_GATED: self.state=State.CONTROL_ACTIVE
        elif self.state==State.CONTROL_ACTIVE: self.state=State.FACE_GATED
        return self.state
    def pause(self, manual=False):
        self.manual_pause=manual or self.manual_pause; self._resume_active_until=None
        if self.state!=State.ERROR: self.state=State.PAUSED
    def toggle_pause(self, face_stable=False):
        if self.state==State.PAUSED:
            self.manual_pause=False; self.state=State.FACE_GATED if face_stable else State.IDLE
        else: self.manual_pause=True; self.state=State.PAUSED
        return self.state
    def set_error(self): self.state=State.ERROR
    def reset(self): self.state=State.IDLE; self.manual_pause=False
