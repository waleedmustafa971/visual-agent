from visual_agent.face_gate import FaceGate
CENTERED=(0.3,0.25,0.4,0.5)  # area 0.20, centre (0.5,0.5)
def test_no_face(): assert not FaceGate().evaluate([], now=0).enabled
def test_multiple_faces(): assert not FaceGate().evaluate([CENTERED,CENTERED], now=0).enabled
def test_too_small(): assert not FaceGate().evaluate([(0.45,0.45,0.1,0.1)], now=0).enabled
def test_off_center(): assert not FaceGate().evaluate([(0.0,0.25,0.4,0.5)], now=0).enabled
def test_stable_after_delay():
    g=FaceGate(stable_seconds=0.5)
    assert not g.evaluate([CENTERED], now=10.0).enabled
    assert g.evaluate([CENTERED], now=10.6).enabled
def test_lost_resets_stability():
    g=FaceGate(stable_seconds=0.5); g.evaluate([CENTERED], now=0); g.evaluate([], now=0.2)
    assert not g.evaluate([CENTERED], now=0.4).enabled

def test_brief_flicker_keeps_stability():
    g=FaceGate(stable_seconds=0.5, grace_seconds=0.75)
    g.evaluate([CENTERED], now=0.0); assert g.evaluate([CENTERED], now=0.6).enabled
    assert not g.evaluate([], now=0.7).enabled          # actions off immediately...
    assert g.evaluate([CENTERED], now=0.9).enabled      # ...but no 0.5s re-stabilise wait
def test_long_loss_resets_stability():
    g=FaceGate(stable_seconds=0.5, grace_seconds=0.75)
    g.evaluate([CENTERED], now=0.0); g.evaluate([], now=0.2)
    assert not g.evaluate([CENTERED], now=2.0).enabled
