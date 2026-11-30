from visual_agent.state_machine import State, VisualAgentStateMachine
def test_flow():
    sm=VisualAgentStateMachine(); assert sm.state==State.IDLE and not sm.can_act
    sm.on_face_stable(); assert sm.state==State.FACE_GATED and not sm.can_act
    sm.toggle_control(); assert sm.state==State.CONTROL_ACTIVE and sm.can_act
    sm.on_face_lost(); assert sm.state==State.PAUSED and not sm.can_act
def test_toggle_back():
    sm=VisualAgentStateMachine(); sm.on_face_stable(); sm.toggle_control(); sm.toggle_control()
    assert sm.state==State.FACE_GATED
def test_manual_pause():
    sm=VisualAgentStateMachine(); sm.on_face_stable(); sm.toggle_pause(face_stable=True)
    assert sm.state==State.PAUSED; sm.on_face_stable(); assert sm.state==State.PAUSED  # manual pause sticks
    sm.toggle_pause(face_stable=True); assert sm.state==State.FACE_GATED
def test_error(): 
    sm=VisualAgentStateMachine(); sm.set_error(); assert sm.state==State.ERROR and not sm.can_act

def test_face_flicker_resumes_active_within_window():
    sm=VisualAgentStateMachine(resume_window_seconds=3.0)
    sm.on_face_stable(0.0); sm.toggle_control(); assert sm.can_act
    sm.on_face_lost(1.0); assert not sm.can_act          # pauses immediately
    sm.on_face_stable(2.0); assert sm.can_act            # auto-resumes within window
    sm.on_face_lost(2.5); sm.on_face_stable(9.0); assert not sm.can_act  # window expired
