"""Hand tracking: MediaPipe Tasks HandLandmarker if models/ present, else legacy Hands.

Returns 21 landmarks as (x, y, z) normalised tuples. Local only.
After each process() call, `last_world` holds the matching metric 3D "world"
landmarks (metres, hand-centred) or None; gestures use them for pinch/finger
geometry because they are not distorted by perspective or frame aspect ratio.
"""
from __future__ import annotations
import os, time
from pathlib import Path
from .gestures import compute_features

HAND_CONNECTIONS=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
                  (9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]

class HandTracker:
    def __init__(self, max_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5, model_path=None,
                 min_presence_confidence=0.5):
        self._ts=0; self.backend=None; self.last_world=None
        candidates=[Path(model_path)] if model_path else [Path("models/hand_landmarker.task"),
                    Path(__file__).resolve().parent.parent/"models/hand_landmarker.task"]
        model=next((c for c in candidates if c and c.exists()), None)
        if model is not None and not os.environ.get("VISUAL_AGENT_USE_LEGACY"):
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision
                opts=vision.HandLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(model)),
                    running_mode=vision.RunningMode.VIDEO, num_hands=int(max_hands),
                    min_hand_detection_confidence=float(min_detection_confidence),
                    min_hand_presence_confidence=float(min_presence_confidence), min_tracking_confidence=float(min_tracking_confidence))
                self._hands=vision.HandLandmarker.create_from_options(opts); self._mp=mp; self.backend="tasks"
                return
            except Exception:
                pass
        try:
            import mediapipe as mp
        except ImportError as e:
            raise RuntimeError("mediapipe is required; install requirements.txt") from e
        self._mp=mp
        self._hands=mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=int(max_hands),
            min_detection_confidence=float(min_detection_confidence), min_tracking_confidence=float(min_tracking_confidence))
        self.backend="legacy"
    def _next_ts(self):
        self._ts=max(self._ts+1, int(time.monotonic()*1000)); return self._ts
    def process(self, frame_bgr):
        import cv2
        rgb=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.last_world=None
        if self.backend=="tasks":
            img=self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res=self._hands.detect_for_video(img, self._next_ts())
            if not res.hand_landmarks: return None, None
            landmarks=[(p.x,p.y,p.z) for p in res.hand_landmarks[0]]
            if getattr(res,"hand_world_landmarks",None):
                self.last_world=[(p.x,p.y,p.z) for p in res.hand_world_landmarks[0]]
            return landmarks, landmarks
        res=self._hands.process(rgb)
        if not res.multi_hand_landmarks: return None, None
        lm=res.multi_hand_landmarks[0]
        if getattr(res,"multi_hand_world_landmarks",None):
            self.last_world=[(p.x,p.y,p.z) for p in res.multi_hand_world_landmarks[0].landmark]
        pts=[(p.x,p.y,p.z) for p in lm.landmark]
        return pts, pts
    @staticmethod
    def features(landmarks, prev_center=None, dt=0.0): return compute_features(landmarks, prev_center, dt)
    def draw(self, frame, landmarks):
        if not landmarks: return
        import cv2
        h,w=frame.shape[:2]; pts=[(int(x*w),int(y*h)) for x,y,*_ in landmarks]
        for a,b in HAND_CONNECTIONS: cv2.line(frame, pts[a], pts[b], (0,255,180), 2)
        for pt in pts: cv2.circle(frame, pt, 3, (0,180,255), -1)
    def close(self):
        try: self._hands.close()
        except Exception: pass
