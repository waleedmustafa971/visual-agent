import numpy as np
from visual_agent import ar_app
from visual_agent.airmouse import AirMouseController
from visual_agent.gestures import Gesture


def test_panel_rect_follows_the_displayed_image():
    r = ar_app.panel_screen_rect((100, 50), (1000, 800), panel=(0.1, 0.2, 0.9, 1.0))
    assert r == (200, 210, 1000, 850)


def test_mapping_region_puts_the_cursor_under_the_displayed_point():
    origin, size, screen = (448, 31), (1024, 768), (1920, 1080)
    c = AirMouseController(*screen, region=ar_app.mapping_region(origin, size, screen), motion="absolute")
    for u, v in ((0.25, 0.4), (0.5, 0.5), (0.9, 0.95)):
        x, y = c.mapper.to_screen(u, v)
        assert abs(x - (origin[0] + u * size[0])) < 2 and abs(y - (origin[1] + v * size[1])) < 2


def test_clamp_keeps_clicks_inside_the_app():
    assert ar_app.clamp_point((5, 2000), (100, 100, 500, 400)) == (102, 398)
    assert ar_app.clamp_point((300, 200), (100, 100, 500, 400)) == (300, 200)


def test_placement_compensates_invisible_borders():
    assert ar_app.placement((100, 100, 900, 700), (7, 0, 7, 7)) == (93, 100, 814, 607)


def _hand(nib_x, gap, y=0.5):
    """Index tip and thumb tip `gap` apart (hand size 0.15) around a nib at nib_x."""
    pts = np.zeros((21, 3)); pts[:, 0] = nib_x; pts[:, 1] = y + 0.05
    pts[0] = [nib_x, y + 0.15, 0]; pts[9] = [nib_x, y, 0]
    pts[6] = [nib_x + 0.01, y - 0.03, 0]; pts[8] = [nib_x + gap / 2, y - 0.06, 0]; pts[4] = [nib_x - gap / 2, y - 0.06, 0]
    return pts


def test_nib_anchor_click_is_pinned_where_the_nib_was_before_the_pinch():
    c = AirMouseController(1000, 1000, region=(0, 0, 1, 1), motion="absolute", anchor="nib", prediction_s=0.0)
    t = 0.0
    for _ in range(30):                       # resting, fingers open, nib at x = 0.5
        t += 1 / 30; out = c.update(_hand(0.5, 0.09), None, Gesture.NONE, Gesture.NONE, t)
    aim = out.target[0]
    # fingers close while the nib drifts right (what really happens as a pinch forms)
    for i, g in enumerate((0.07, 0.05, 0.03, 0.012)):
        t += 1 / 30; out = c.update(_hand(0.5 + 0.008 * (i + 1), g), None, Gesture.NONE, Gesture.NONE, t)
    assert out.button_down
    assert abs(out.target[0] - aim) <= 4      # the click lands where you aimed, not where the nib drifted


def test_palm_anchor_is_still_the_default():
    assert AirMouseController(1000, 1000).anchor_mode == "palm"


def run_dwell(d, pts, active=True, fps=30):
    out = []
    for i, p in enumerate(pts):
        out.append(d.update(p, active, i / fps))
    return out


def test_hold_still_clicks_once_where_the_ring_is():
    d = ar_app.DwellClicker(dwell_s=0.7, radius_px=22)
    jitter = [(500 + (i % 3) * 4, 300 - (i % 2) * 5) for i in range(40)]      # 1.3 s of small tremor
    out = run_dwell(d, jitter)
    clicks = [t for t, c in out if c]
    assert len(clicks) == 1 and clicks[0] == (500, 300)                         # pinned at the spot, not the tremor
    assert d.progress == 0.0                                                    # spent: no repeat while resting


def test_moving_cancels_and_rearm_needs_moving_away():
    d = ar_app.DwellClicker(dwell_s=0.7, radius_px=22, rearm_px=35)
    moving = [(100 + 15 * i, 300) for i in range(40)]                            # sweeping across: never clicks
    assert not any(c for _, c in run_dwell(d, moving))
    d = ar_app.DwellClicker(dwell_s=0.3, radius_px=22, rearm_px=35)
    out = run_dwell(d, [(400, 400)] * 15 + [(420, 400)] * 15 + [(480, 400)] * 15)
    assert sum(c for _, c in out) == 2                                          # 20 px nudge: no second click; 80 px: yes


def test_not_pointing_never_clicks():
    d = ar_app.DwellClicker(dwell_s=0.3)
    assert not any(c for _, c in run_dwell(d, [(400, 400)] * 40, active=False)) and d.progress == 0.0


def test_driver_click_is_a_left_down_up_at_the_cursor():
    from tests.test_camera_driver import FakeBackend
    from visual_agent.mouse_driver import MouseDriver
    import time
    b = FakeBackend(); drv = MouseDriver(backend=b, follow=1.0); t = time.monotonic()
    drv.set_target((600, 500)); drv._tick(t)
    drv.click(); drv._tick(t + 0.01)
    assert b.events[-2:] == [("left", True), ("left", False)] and b.pos == (600, 500) and not drv.button_down
    drv._tick(t + 0.02); assert b.events[-1] != ("left", True)                  # exactly one click


def test_tip_anchor_puts_the_cursor_on_the_index_fingertip():
    c = AirMouseController(1000, 1000, region=(0, 0, 1, 1), motion="absolute", anchor="tip", prediction_s=0.0)
    for i in range(30): out = c.update(_hand(0.5, 0.09), None, Gesture.INDEX_ONLY, Gesture.INDEX_ONLY, i / 30)
    assert abs(out.target[0] - (0.5 + 0.045) * 999) < 3 and abs(out.anchor[0] - 0.545) < 1e-6
