from visual_agent.face_gate import FaceGate, drop_hand_boxes, hand_bbox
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
    r=g.evaluate([], now=0.7)
    assert r.enabled and "HOLD" in r.reason             # brief dropout no longer cuts control...
    assert g.evaluate([CENTERED], now=0.9).enabled      # ...and no 0.5s re-stabilise wait
def test_long_loss_resets_stability():
    g=FaceGate(stable_seconds=0.5, grace_seconds=0.75)
    g.evaluate([CENTERED], now=0.0); g.evaluate([], now=0.2)
    assert not g.evaluate([CENTERED], now=2.0).enabled

def test_dropout_beyond_grace_pauses_without_hand():
    g=FaceGate(stable_seconds=0.5, grace_seconds=0.75, hand_keepalive_seconds=10)
    g.evaluate([CENTERED], now=0.0); assert g.evaluate([CENTERED], now=0.6).enabled
    assert not g.evaluate([], now=1.5).enabled          # 0.9s gone, no hand -> pause

def test_hand_keeps_control_while_face_hidden():
    g=FaceGate(stable_seconds=0.5, grace_seconds=0.75, hand_keepalive_seconds=10)
    g.evaluate([CENTERED], now=0.0); g.evaluate([CENTERED], now=0.6)
    r=g.evaluate([], now=5.0, hand_present=True); assert r.enabled and "HAND" in r.reason
    assert g.evaluate([CENTERED], now=6.0).enabled      # face back: no re-stabilise blip
    assert not g.evaluate([], now=20.0, hand_present=True).enabled  # keepalive expired

def test_multiple_faces_pause_even_during_hold():
    g=FaceGate(stable_seconds=0.5, grace_seconds=2.0, hand_keepalive_seconds=10)
    g.evaluate([CENTERED], now=0.0); g.evaluate([CENTERED], now=0.6)
    assert not g.evaluate([CENTERED,CENTERED], now=0.7, hand_present=True).enabled

def test_small_background_face_ignored():
    g=FaceGate(stable_seconds=0.0, secondary_face_ratio=0.35)
    assert g.evaluate([CENTERED,(0.0,0.0,0.05,0.05)], now=0.0).enabled
    assert not FaceGate(stable_seconds=0.0).evaluate([CENTERED,(0.0,0.0,0.05,0.05)], now=0.0).enabled

def test_never_stable_face_does_not_hold():
    g=FaceGate(stable_seconds=0.5, grace_seconds=2.0, hand_keepalive_seconds=10)
    g.evaluate([CENTERED], now=0.0)
    assert not g.evaluate([], now=0.1, hand_present=True).enabled

def test_palm_misdetected_as_face_is_dropped():
    palm=(0.70,0.40,0.15,0.2)                        # "face" box centred on the hand
    lm=[(0.70+0.15*i/20, 0.38+0.25*i/20, 0) for i in range(21)]
    kept=drop_hand_boxes([CENTERED, palm], hand_bbox(lm))
    assert kept==[CENTERED] and FaceGate(stable_seconds=0).evaluate(kept, now=0).enabled
    assert drop_hand_boxes([palm], hand_bbox(lm))==[palm]   # never drops a lone face
