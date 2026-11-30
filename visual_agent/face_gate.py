"""Face-presence gating only -- NOT identity/biometric recognition."""
from __future__ import annotations
from dataclasses import dataclass
import time

@dataclass
class FaceGateResult:
    enabled: bool; reason: str; face_count: int = 0; area_ratio: float = 0.0; stable: bool = False

class FaceGate:
    def __init__(self, min_face_area_ratio=0.08, center_tolerance=0.35, stable_seconds=0.5, enabled=True, grace_seconds=0.75):
        self.min_face_area_ratio=float(min_face_area_ratio); self.center_tolerance=float(center_tolerance)
        self.stable_seconds=float(stable_seconds); self.enabled=bool(enabled); self._valid_since=None
        self.grace_seconds=float(grace_seconds); self._last_valid=None
    def reset(self): self._valid_since=None; self._last_valid=None
    def _maybe_reset(self, now):
        # Brief detector flicker (< grace) must not restart the stability clock.
        if self._last_valid is None or now-self._last_valid>self.grace_seconds: self._valid_since=None
    def evaluate(self, boxes, now: float | None = None):
        """boxes: iterable of normalized (x, y, w, h) in [0,1]."""
        now = time.monotonic() if now is None else now
        boxes = list(boxes or [])
        if not self.enabled:
            return FaceGateResult(True, "face gate disabled", len(boxes), stable=True)
        if len(boxes) != 1:
            self._maybe_reset(now)
            return FaceGateResult(False, "FACE NOT DETECTED" if not boxes else "MULTIPLE FACES", len(boxes))
        x,y,w,h = [float(v) for v in boxes[0]]
        area = max(0.0,w)*max(0.0,h)
        if area < self.min_face_area_ratio:
            self._maybe_reset(now); return FaceGateResult(False, "FACE TOO SMALL / TOO FAR", 1, area)
        cx, cy = x+w/2, y+h/2
        half = self.center_tolerance/2
        if not (0.5-half <= cx <= 0.5+half and 0.5-half <= cy <= 0.5+half):
            self._maybe_reset(now); return FaceGateResult(False, "FACE NOT CENTERED", 1, area)
        if self._last_valid is not None and now-self._last_valid>self.grace_seconds: self._valid_since=None
        self._last_valid=now
        if self._valid_since is None: self._valid_since=now
        stable = (now-self._valid_since) >= self.stable_seconds
        return FaceGateResult(stable, "FACE STABLE" if stable else "FACE STABILIZING", 1, area, stable)

class FaceDetector:
    """Face detection: MediaPipe Tasks API if models/ present, else legacy solutions.

    Local only. Run download_models.py to fetch the Tasks model.
    """
    def __init__(self, min_detection_confidence=0.6, model_path=None):
        import os, time
        from pathlib import Path
        self._time=time; self._ts=0; self.backend=None; self.min_score=float(min_detection_confidence)
        candidates=[Path(model_path)] if model_path else [Path("models/blaze_face_short_range.tflite"),
                    Path(__file__).resolve().parent.parent/"models/blaze_face_short_range.tflite"]
        model=next((c for c in candidates if c and c.exists()), None)
        if model is not None and not os.environ.get("VISUAL_AGENT_USE_LEGACY"):
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision
                opts=vision.FaceDetectorOptions(base_options=mp_python.BaseOptions(model_asset_path=str(model)),
                    running_mode=vision.RunningMode.VIDEO, min_detection_confidence=float(min_detection_confidence))
                self._detector=vision.FaceDetector.create_from_options(opts); self._mp=mp; self.backend="tasks"
                return
            except Exception:
                pass  # fall through to legacy
        try:
            import mediapipe as mp
        except ImportError as e:
            raise RuntimeError("mediapipe is required for face detection; install requirements.txt") from e
        self._mp=mp
        self._detector=mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=float(min_detection_confidence))
        self.backend="legacy"
    def _next_ts(self):
        self._ts=max(self._ts+1, int(self._time.monotonic()*1000)); return self._ts
    def detect(self, frame_bgr):
        import cv2
        rgb=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.backend=="tasks":
            img=self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res=self._detector.detect_for_video(img, self._next_ts())
            h,w=frame_bgr.shape[:2]; boxes=[]
            for d in (res.detections or []):
                score=float(d.categories[0].score) if d.categories else 1.0
                if score<self.min_score: continue
                bb=d.bounding_box
                boxes.append((bb.origin_x/w, bb.origin_y/h, bb.width/w, bb.height/h))
            return boxes
        res=self._detector.process(rgb)
        boxes=[]
        if res.detections:
            for d in res.detections:
                score=float(d.score[0]) if getattr(d,"score",None) else 1.0
                if score<self.min_score: continue
                bb=d.location_data.relative_bounding_box
                boxes.append((bb.xmin, bb.ymin, bb.width, bb.height))
        return boxes
    def close(self):
        try: self._detector.close()
        except Exception: pass
