"""Landmark recorder / loader for replay tests. Stores hand landmarks only --
never camera images -- as JSON lines in recordings/ (git-ignored).

Press `r` in the agent to start/stop recording. To turn a recording into a
regression test, copy it to tests/fixtures/recordings/ and add a matching
`<name>.expect.json` (e.g. {"presses": 2, "drags": 1}); tests/test_replay.py
replays every fixture through the classifier and air-mouse controller.
"""
from __future__ import annotations
import json, time
from pathlib import Path


class LandmarkRecorder:
    def __init__(self, folder: str | Path = "recordings"):
        self.folder = Path(folder); self._fh = None; self.path = None; self.frames = 0

    @property
    def active(self) -> bool: return self._fh is not None

    def start(self) -> Path:
        self.stop(); self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / time.strftime("session_%Y%m%d_%H%M%S.jsonl")
        self._fh = self.path.open("w", encoding="utf-8"); self.frames = 0
        return self.path

    def write(self, t: float, landmarks, world=None, gesture: str = ""):
        if self._fh is None: return
        rec = {"t": round(float(t), 4), "lm": None if landmarks is None else [[round(float(v), 5) for v in p[:3]] for p in landmarks],
               "world": None if world is None else [[round(float(v), 5) for v in p[:3]] for p in world], "g": gesture}
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n"); self.frames += 1

    def stop(self):
        if self._fh is not None:
            self._fh.close(); self._fh = None


def load_recording(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
