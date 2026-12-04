"""Replay recorded landmark sequences through the real classifier + air-mouse
controller and check the resulting mouse events. Add real sessions by pressing
`r` in the agent, copying the .jsonl here with a `<name>.expect.json` sidecar."""
import json
from pathlib import Path
import numpy as np, pytest
from visual_agent.airmouse import AirMouseController
from visual_agent.gestures import Gesture, classify_hand
from visual_agent.recorder import LandmarkRecorder, load_recording
from visual_agent.smoothing import GestureDebouncer

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "recordings").glob("*.jsonl"))

def replay(frames, motion="relative", threshold=0.28):
    c = AirMouseController(1920, 1080, motion=motion, pinch_threshold=threshold); c.sync_cursor((960, 540))
    deb = GestureDebouncer(3); presses = drags = 0; was = False; press_pos = None
    for f in frames:
        if f["lm"] is None:
            c.lost(); was = False; continue
        raw = classify_hand(f["lm"], threshold, world=f["world"]); g = deb.update(raw) or Gesture.NONE
        o = c.update(f["lm"], f["world"], g, raw, f["t"])
        if c.needs_sync: c.sync_cursor((960, 540))
        if o.button_down and not was: presses += 1; press_pos = o.target
        if was and not o.button_down and np.hypot(o.target[0] - press_pos[0], o.target[1] - press_pos[1]) > 50: drags += 1
        was = o.button_down
    return presses, drags

@pytest.mark.parametrize("path", FIXTURES, ids=[p.stem for p in FIXTURES])
def test_replay_fixture(path):
    expect = json.loads(path.with_suffix(".expect.json").read_text())
    presses, drags = replay(load_recording(path), expect.get("motion", "relative"), expect.get("threshold", 0.28))
    assert presses == expect["presses"]
    if "drags" in expect: assert drags == expect["drags"]

def test_fixtures_present():
    assert FIXTURES, "no replay fixtures found"

def test_recorder_roundtrip(tmp_path):
    r = LandmarkRecorder(tmp_path); path = r.start()
    lm = [(0.1 * i, 0.2, 0.0) for i in range(21)]
    r.write(0.0, lm, None, "NONE"); r.write(0.033, None, None, "NONE"); r.stop()
    frames = load_recording(path)
    assert len(frames) == 2 and frames[0]["lm"][3][0] == 0.3 and frames[1]["lm"] is None and not r.active
