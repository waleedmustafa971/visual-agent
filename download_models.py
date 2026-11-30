"""Download the MediaPipe Tasks model files (local, one-time, ~9 MB total).

Models come from Google's public MediaPipe model bucket. No API key needed.
Files are saved to models/ and are used by the Tasks-API detectors; if they
are absent, the app falls back to the legacy MediaPipe solutions API.
"""
from pathlib import Path
import urllib.request

MODELS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "blaze_face_short_range.tflite": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
}

def main():
    out = Path(__file__).parent / "models"; out.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        dest = out / name
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"exists: {dest} ({dest.stat().st_size} bytes)"); continue
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"saved: {dest} ({dest.stat().st_size} bytes)")

if __name__ == "__main__":
    main()
