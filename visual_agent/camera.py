"""Webcam wrapper (lazy cv2 import for testability)."""
from __future__ import annotations
import logging
log=logging.getLogger("visual_agent")
class CameraError(RuntimeError): pass

class Camera:
    def __init__(self, index=0, width=1280, height=720, mirror=True):
        self.index=index; self.width=width; self.height=height; self.mirror=mirror; self._cap=None
    def open(self):
        try: import cv2
        except ImportError as e: raise CameraError("opencv-python not installed; run: pip install -r requirements.txt") from e
        self._cv2=cv2; self._cap=cv2.VideoCapture(self.index)
        if not self._cap or not self._cap.isOpened():
            raise CameraError(f"Camera {self.index} not found or permission denied. Check OS camera permissions.")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,self.width); self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT,self.height)
        return self
    def read(self):
        if not self._cap: raise CameraError("camera not opened")
        ok, frame=self._cap.read()
        if not ok or frame is None: return None
        if self.mirror: frame=self._cv2.flip(frame,1)
        return frame
    def release(self):
        if self._cap: self._cap.release(); self._cap=None
    __enter__=lambda s: s.open()
    def __exit__(self,*a): self.release()
