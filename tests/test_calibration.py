from visual_agent.airmouse import AirMouseMapper
from visual_agent.calibration import CalibrationTracker
from visual_agent.target_window import is_visual_agent, truncate_title

def test_calibration_recommendations():
    c=CalibrationTracker()
    for _ in range(25): c.add_face(0.10)
    for r in [0.15]*10+[0.9]*25: c.add_pinch(r)
    rec=c.recommendations()
    assert abs(rec["min_face_area_ratio"]-0.065)<1e-9
    assert 0.18 <= rec["pinch_threshold"] <= 0.55
    assert c.ready

def test_calibration_not_ready():
    assert CalibrationTracker().recommendations()=={}

def test_airmouse_mapping_and_deadzone():
    m=AirMouseMapper(1000, 1000, margin=0.0, dead_zone_px=5)
    assert m.map(0.5, 0.5)==(499, 499)
    assert m.map(0.502, 0.5) is None      # within dead-zone
    assert m.map(0.9, 0.5)[0] > 800
    m.reset(); assert m.map(0.5, 0.5)==(499, 499)

def test_target_helpers():
    assert truncate_title("x"*40, 10)=="x"*9+"~"
    assert is_visual_agent("Visual Agent (local)") and not is_visual_agent("Chrome")
