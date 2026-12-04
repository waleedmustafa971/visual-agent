"""Threaded, self-healing webcam capture (lazy cv2 import for testability).

Why threaded: the old loop read the camera and ran both models on one thread,
so every slow inference made it miss frames (9-14 FPS with a hand in view).
A background reader always keeps the *latest* frame ready, so processing never
waits on the camera and stale frames are dropped instead of queued.

Why self-healing: one failed read used to end the whole program. Now failed
reads / stalls trigger an automatic reopen (with backoff) while the UI keeps
running and shows "CAMERA RECONNECTING".
"""
from __future__ import annotations
import logging, os, platform, threading, time

log = logging.getLogger("visual_agent")


class CameraError(RuntimeError):
    pass


def _backend_candidates(cv2, backend: str):
    """Ordered list of (name, api_id) to try. 'auto' prefers DirectShow on Windows
    (opens reliably, rarely drops frames) and falls back to Media Foundation."""
    backend = (backend or "auto").lower()
    table = {"dshow": getattr(cv2, "CAP_DSHOW", 700), "msmf": getattr(cv2, "CAP_MSMF", 1400),
             "v4l2": getattr(cv2, "CAP_V4L2", 200), "avfoundation": getattr(cv2, "CAP_AVFOUNDATION", 1200),
             "any": getattr(cv2, "CAP_ANY", 0)}
    if backend in table:
        return [(backend, table[backend]), ("any", table["any"])] if backend != "any" else [("any", table["any"])]
    system = platform.system()
    if system == "Windows":
        return [("dshow", table["dshow"]), ("msmf", table["msmf"]), ("any", table["any"])]
    if system == "Linux":
        return [("v4l2", table["v4l2"]), ("any", table["any"])]
    return [("any", table["any"])]


class Camera:
    def __init__(self, index=0, width=640, height=480, mirror=True, backend="auto", fps=30,
                 mjpg=False, exposure=None, stall_seconds=2.5, max_failed_reads=15, capture_factory=None):
        self.index = index; self.width = int(width); self.height = int(height); self.mirror = bool(mirror)
        self.backend = backend; self.fps = fps; self.mjpg = bool(mjpg); self.exposure = exposure
        self.stall_seconds = float(stall_seconds); self.max_failed_reads = int(max_failed_reads)
        self._factory = capture_factory  # tests inject a fake VideoCapture factory
        self._cv2 = None; self._cap = None; self._thread = None; self._running = False
        self._lock = threading.Lock(); self._new = threading.Condition(self._lock)
        self._frame = None; self._frame_id = 0; self._read_id = 0
        self._last_frame_t = 0.0; self._gen = 0
        self.status = "stopped"; self.backend_name = None; self.reconnects = 0

    # ---------------------------------------------------------------- opening
    def _open_capture(self):
        cv2 = self._cv2
        if self._factory is not None:
            cap = self._factory(self.index)
            return (cap, "fake") if cap is not None and cap.isOpened() else (None, None)
        for name, api in _backend_candidates(cv2, self.backend):
            try:
                cap = cv2.VideoCapture(self.index, api)
            except Exception:
                cap = None
            if cap is None or not cap.isOpened():
                if cap is not None: cap.release()
                continue
            if self.mjpg: cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if self.fps: cap.set(cv2.CAP_PROP_FPS, float(self.fps))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if self.exposure is not None:
                # Optional low-light fix: fixed exposure keeps 30 FPS (auto exposure drops to
                # ~15 FPS in dim rooms, which blurs fast hand movement). Camera-specific.
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if name == "dshow" else 1)
                cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
            ok, frame = cap.read()  # some drivers report opened but never deliver frames
            if ok and frame is not None:
                return cap, name
            cap.release()
        return None, None

    def open(self):
        if self._factory is None:
            os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # MSMF opens ~10x faster
            try:
                import cv2
            except ImportError as e:
                raise CameraError("opencv-python not installed; run: pip install -r requirements.txt") from e
            self._cv2 = cv2
        cap, name = self._open_capture()
        if cap is None:
            raise CameraError(f"Camera {self.index} not found, busy, or permission denied. "
                              "Close other camera apps (Teams/Zoom/Camera), check Windows Settings > Privacy > Camera, "
                              "or try --camera 1.")
        self._cap = cap; self.backend_name = name; self.status = "ok"
        self._last_frame_t = time.monotonic(); self._running = True
        log.info("Camera %s opened via %s", self.index, name)
        self._start_reader()
        return self

    def _start_reader(self):
        self._gen += 1
        self._thread = threading.Thread(target=self._reader, args=(self._gen,), name="camera-reader", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- reader
    def _reader(self, gen):
        fails = 0; backoff = 0.5
        while self._running and gen == self._gen:
            cap = self._cap
            if cap is None:
                self.status = "reconnecting"
                new, name = self._open_capture()
                if gen != self._gen:  # a watchdog replaced this reader meanwhile
                    if new is not None: new.release()
                    return
                if new is None:
                    time.sleep(backoff); backoff = min(backoff * 1.6, 3.0); continue
                self._cap = new; self.backend_name = name; self.reconnects += 1; fails = 0; backoff = 0.5
                self._last_frame_t = time.monotonic(); self.status = "ok"
                log.warning("Camera reconnected via %s (reconnect #%d)", name, self.reconnects)
                continue
            try:
                ok, frame = cap.read()
            except Exception as e:  # driver hiccup
                log.warning("camera read raised: %s", e); ok, frame = False, None
            if gen != self._gen:
                # replaced by the watchdog while blocked in read(): release our own handle
                if cap is not self._cap: _safe_release(cap)
                return
            if ok and frame is not None:
                fails = 0
                if self.mirror and self._cv2 is not None: frame = self._cv2.flip(frame, 1)
                with self._new:
                    self._frame = frame; self._frame_id += 1; self._last_frame_t = time.monotonic()
                    self.status = "ok"; self._new.notify_all()
                continue
            fails += 1
            if fails >= self.max_failed_reads or time.monotonic() - self._last_frame_t > self.stall_seconds:
                log.warning("Camera stopped delivering frames (%d failed reads); reopening", fails)
                self._drop_capture()
                fails = 0
            else:
                time.sleep(0.01)

    def _drop_capture(self):
        cap, self._cap = self._cap, None
        self.status = "reconnecting"
        if cap is not None:
            try: cap.release()
            except Exception: pass

    # ---------------------------------------------------------------- public
    def read(self, timeout: float = 0.5):
        """Return the newest frame not yet returned, waiting up to `timeout` seconds.
        Returns None while the camera is stalled/reconnecting (the caller keeps running)."""
        if not self._running: raise CameraError("camera not opened")
        deadline = time.monotonic() + timeout
        with self._new:
            while self._frame_id == self._read_id:
                remaining = deadline - time.monotonic()
                if remaining <= 0: break
                self._new.wait(remaining)
            if self._frame_id == self._read_id:
                self._watchdog()
                return None
            self._read_id = self._frame_id
            return self._frame

    def _watchdog(self):
        """If the reader thread is blocked inside a hung driver call, start a fresh one."""
        if self.status == "ok" and time.monotonic() - self._last_frame_t > self.stall_seconds * 2:
            log.warning("Camera reader appears hung; restarting capture")
            self.status = "reconnecting"
            # Never release a capture another thread is blocked in (can crash some drivers):
            # the old reader releases its own handle once its read() returns.
            self._cap = None
            self._last_frame_t = time.monotonic()  # rate-limit restarts to one per stall window
            self._start_reader()

    @property
    def seconds_since_frame(self) -> float:
        return time.monotonic() - self._last_frame_t if self._last_frame_t else 0.0

    def release(self):
        self._running = False; self._gen += 1
        with self._new: self._new.notify_all()
        t = self._thread
        if t is not None and t.is_alive(): t.join(timeout=1.0)
        if self._cap is not None:
            _safe_release(self._cap); self._cap = None
        self.status = "stopped"

    def __enter__(self): return self.open()
    def __exit__(self, *a): self.release()


def _safe_release(cap):
    try: cap.release()
    except Exception: pass
