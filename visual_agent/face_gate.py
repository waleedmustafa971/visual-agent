"""Face-presence gating only -- NOT identity/biometric recognition."""
from __future__ import annotations
from dataclasses import dataclass
import time

@dataclass
class FaceGateResult:
    enabled: bool; reason: str; face_count: int = 0; area_ratio: float = 0.0; stable: bool = False

def hand_bbox(landmarks, pad: float = 0.1):
    """Normalised (x0, y0, x1, y1) around the hand landmarks, padded by `pad` of its size."""
    xs=[float(p[0]) for p in landmarks]; ys=[float(p[1]) for p in landmarks]
    x0,x1,y0,y1=min(xs),max(xs),min(ys),max(ys); px=(x1-x0)*pad; py=(y1-y0)*pad
    return (x0-px, y0-py, x1+px, y1+py)

def drop_hand_boxes(boxes, hbox):
    """When several 'faces' are detected, discard those centred on the tracked hand.

    The face detector sometimes fires on an open palm, which made the gate report
    MULTIPLE FACES and pause control the moment you raised your hand. Only applied
    when >1 box is present, so a real face is never dropped on its own.
    """
    boxes=list(boxes or [])
    if hbox is None or len(boxes)<2: return boxes
    x0,y0,x1,y1=hbox
    keep=[b for b in boxes if not (x0<=b[0]+b[2]/2<=x1 and y0<=b[1]+b[3]/2<=y1)]
    return keep if keep else boxes[:1]

class FaceGate:
    """Decides whether a present, centred user is in front of the camera.

    Stability features (each fixes a cause of "control keeps cutting out"):
    - grace_seconds: once the face is stable, a brief detector dropout (blink of
      the model, motion blur, head turn) keeps control enabled instead of
      pausing instantly and forcing a re-stabilise wait.
    - hand_keepalive_seconds: a tracked hand often covers the face (air mouse,
      drawing). While a hand is present, control stays enabled this long after
      the face was last seen. Multiple faces still pause immediately.
    - secondary_face_ratio: faces smaller than this fraction of the largest face
      (posters, people far behind you, false positives) are ignored.
    """
    def __init__(self, min_face_area_ratio=0.08, center_tolerance=0.35, stable_seconds=0.5, enabled=True,
                 grace_seconds=0.75, hand_keepalive_seconds=0.0, secondary_face_ratio=0.0):
        self.min_face_area_ratio=float(min_face_area_ratio); self.center_tolerance=float(center_tolerance)
        self.stable_seconds=float(stable_seconds); self.enabled=bool(enabled); self._valid_since=None
        self.grace_seconds=float(grace_seconds); self._last_valid=None
        self.hand_keepalive_seconds=float(hand_keepalive_seconds); self.secondary_face_ratio=float(secondary_face_ratio)
        self._was_enabled=False
    def reset(self): self._valid_since=None; self._last_valid=None; self._was_enabled=False
    def _maybe_reset(self, now):
        # Brief detector flicker (< grace) must not restart the stability clock.
        if self._last_valid is None or now-self._last_valid>self.grace_seconds: self._valid_since=None
    def _filter(self, boxes):
        if self.secondary_face_ratio<=0 or len(boxes)<2: return boxes
        areas=[max(0.0,float(b[2]))*max(0.0,float(b[3])) for b in boxes]; big=max(areas)
        return [b for b,a in zip(boxes,areas) if a>=self.secondary_face_ratio*big]
    def _instant(self, boxes):
        """(valid, reason, count, area) for this frame alone."""
        if len(boxes) != 1:
            return False, ("FACE NOT DETECTED" if not boxes else "MULTIPLE FACES"), len(boxes), 0.0
        x,y,w,h = [float(v) for v in boxes[0]]
        area = max(0.0,w)*max(0.0,h)
        if area < self.min_face_area_ratio: return False, "FACE TOO SMALL / TOO FAR", 1, area
        cx, cy = x+w/2, y+h/2
        half = self.center_tolerance/2
        if not (0.5-half <= cx <= 0.5+half and 0.5-half <= cy <= 0.5+half): return False, "FACE NOT CENTERED", 1, area
        return True, "", 1, area
    def evaluate(self, boxes, now: float | None = None, hand_present: bool = False):
        """boxes: iterable of normalized (x, y, w, h) in [0,1]."""
        now = time.monotonic() if now is None else now
        boxes = self._filter(list(boxes or []))
        if not self.enabled:
            return FaceGateResult(True, "face gate disabled", len(boxes), stable=True)
        valid, reason, count, area = self._instant(boxes)
        if not valid:
            since = None if self._last_valid is None else now-self._last_valid
            if self._was_enabled and since is not None and reason != "MULTIPLE FACES":
                if since <= self.grace_seconds:
                    return FaceGateResult(True, "FACE HOLD (brief dropout)", count, area, True)
                if hand_present and since <= self.hand_keepalive_seconds:
                    return FaceGateResult(True, "FACE HIDDEN - HAND ACTIVE", count, area, True)
            self._maybe_reset(now); self._was_enabled=False
            return FaceGateResult(False, reason, count, area)
        # Face back after a held dropout: stay enabled (no re-stabilise wait / no pause blip).
        if self._last_valid is not None and now-self._last_valid>self.grace_seconds and not self._was_enabled:
            self._valid_since=None
        self._last_valid=now
        if self._valid_since is None: self._valid_since=now
        stable = (now-self._valid_since) >= self.stable_seconds
        self._was_enabled = stable
        return FaceGateResult(stable, "FACE STABLE" if stable else "FACE STABILIZING", 1, area, stable)

class FaceDetector:
    """Face detection: MediaPipe Tasks API if models/ present, else legacy solutions.

    Local only. Run download_models.py to fetch the Tasks model.
    """
    def __init__(self, min_detection_confidence=0.5, model_path=None):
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
