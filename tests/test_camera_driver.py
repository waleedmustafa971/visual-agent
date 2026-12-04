import threading, time
import numpy as np
from visual_agent.camera import Camera, CameraError
from visual_agent.mouse_driver import MouseDriver

class FakeCap:
    """Delivers `good` frames, then fails forever (simulates an unplugged / dropped camera)."""
    opened=0
    def __init__(self, good=5): self.good=good; self.n=0; FakeCap.opened+=1
    def isOpened(self): return True
    def read(self):
        time.sleep(0.005); self.n+=1
        return (True, np.full((4,4,3), self.n, np.uint8)) if self.n<=self.good else (False, None)
    def release(self): pass

def test_camera_survives_dropout_and_reconnects():
    FakeCap.opened=0
    cam=Camera(capture_factory=lambda i: FakeCap(), stall_seconds=0.3, max_failed_reads=5, mirror=False).open()
    try:
        assert cam.read(timeout=1.0) is not None
        deadline=time.monotonic()+3
        while cam.reconnects==0 and time.monotonic()<deadline: cam.read(timeout=0.1)
        assert cam.reconnects>=1 and FakeCap.opened>=2   # reopened instead of exiting
        assert cam.read(timeout=1.0) is not None          # frames flow again
    finally:
        cam.release()

def test_camera_open_failure_raises():
    class Closed:
        def isOpened(self): return False
        def release(self): pass
    try:
        Camera(capture_factory=lambda i: Closed()).open(); assert False
    except CameraError: pass

class FakeBackend:
    def __init__(self): self.pos=(500,500); self.events=[]
    def screen_size(self): return (1000,1000)
    def position(self): return self.pos
    def move(self,x,y): self.pos=(x,y); self.events.append(("move",x,y))
    def button(self, down, right=False): self.events.append(("right" if right else "left", down))

def test_driver_glides_presses_and_releases():
    b=FakeBackend(); d=MouseDriver(backend=b, follow=0.5)
    d.set_target((600,500)); d.set_button(True)
    for i in range(20): d._tick(i*0.008)
    assert abs(b.pos[0]-600)<=1 and ("left",True) in b.events
    d.release(); d._tick(1.0); assert b.events[-1]==("left",False) and not d.button_down

def test_driver_yields_to_physical_mouse_and_failsafe():
    b=FakeBackend(); paused=[]; d=MouseDriver(backend=b, follow=1.0, on_failsafe=lambda: paused.append(1))
    t=time.monotonic()
    d.set_target((600,600)); d.set_button(True); d._tick(t); assert d.button_down
    b.pos=(100,100)                           # user grabbed the real mouse
    d._tick(t+0.01); assert d.overridden and not d.button_down and b.pos==(100,100)
    b.pos=(0,0); d._tick(t+2.0); assert paused

def test_driver_watchdog_releases_when_main_loop_stalls():
    b=FakeBackend(); d=MouseDriver(backend=b, follow=1.0)
    d.set_target((600,600)); d.set_button(True); d.heartbeat(); d._tick(time.monotonic()); assert d.button_down
    d._beat-=1.0                               # main loop frozen for 1 s
    d._tick(time.monotonic()); assert not d.button_down and b.events[-1]==("left",False)
