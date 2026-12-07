import numpy as np
import pytest
from visual_agent.ar_panel import ARPanel as _ARPanel, DwellTracker, LAUNCHER, SHEET_AREA, PenState
from visual_agent.gestures import Gesture

FPS = 30.0


def ARPanel(**kw):          # the sheet tests need the sheet in the menu (default menu = Paint only)
    kw.setdefault("tools", ["paint", "sheet"]); return _ARPanel(**kw)
POINT = Gesture.INDEX_ONLY
TWO = Gesture.INDEX_MIDDLE


def centre(rect):
    return ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)


class Clock:
    def __init__(self): self.t = 0.0

    def run(self, ar, tip, pose, seconds, **kw):
        out = None
        for _ in range(int(seconds * FPS)):
            self.t += 1 / FPS; out = ar.update(tip, pose, self.t, **kw)
        return out


def button(ar, bid):
    return next(b for b in ar.buttons() if b.id == bid)


def open_sheet(ar, clk):
    clk.run(ar, centre(LAUNCHER), POINT, 0.8)
    assert ar.view == "menu"
    clk.run(ar, centre(button(ar, "tool:sheet").rect), POINT, 0.8)
    assert ar.view == "sheet"
    clk.run(ar, None, Gesture.NONE, 0.7, hand_present=False)   # hand leaves, comes back after the open-block


def test_dwell_fires_once_and_needs_leaving_to_refire():
    d = DwellTracker()
    fired = [d.update("b", i / FPS, 0.5) for i in range(40)]
    assert fired.count("b") == 1
    assert d.update(None, 2.0, 0.5) is None
    fired = [d.update("b", 2.0 + i / FPS, 0.5) for i in range(1, 40)]
    assert fired.count("b") == 1


def test_pen_state_ignores_single_frame_flicker():
    p = PenState()
    assert p.update(True) is False and p.update(True) is True
    assert p.update(False) is True and p.update(True) is True   # 1-frame blip keeps the stroke
    assert p.update(False) is True and p.update(False) is False


def test_touch_launcher_opens_menu_and_short_hover_does_not():
    ar = ARPanel(dwell_seconds=0.6); clk = Clock()
    clk.run(ar, centre(LAUNCHER), POINT, 0.3)
    assert ar.view == "closed"
    clk.run(ar, (0.5, 0.5), POINT, 0.2)            # moved away before the dwell finished
    clk.run(ar, centre(LAUNCHER), POINT, 0.4)
    assert ar.view == "closed"
    clk.run(ar, centre(LAUNCHER), POINT, 0.4)
    assert ar.view == "menu" and ar.active


def test_open_hand_or_fist_never_touches():
    ar = ARPanel(); clk = Clock()
    for pose in (Gesture.OPEN_PALM, Gesture.FIST, Gesture.PINCH):
        assert clk.run(ar, centre(LAUNCHER), pose, 1.5) is False
    assert ar.view == "closed"


def test_launcher_ignored_while_desktop_drag_in_progress():
    ar = ARPanel(); clk = Clock()
    assert clk.run(ar, centre(LAUNCHER), POINT, 1.5, busy=True) is False
    assert ar.view == "closed"


def test_capture_only_while_panel_in_use():
    ar = ARPanel(); clk = Clock()
    assert clk.run(ar, (0.3, 0.6), POINT, 0.5) is False   # closed, finger elsewhere: desktop keeps control
    assert clk.run(ar, centre(LAUNCHER), POINT, 0.3) is True  # resting on the launcher
    open_sheet(ar, clk)
    assert clk.run(ar, (0.3, 0.6), Gesture.OPEN_PALM, 0.2) is True   # sheet open: hand belongs to AR


def test_index_finger_draws_two_fingers_do_not():
    ar = ARPanel(pen_mode="point"); clk = Clock(); open_sheet(ar, clk)
    x0, y0, x1, y1 = SHEET_AREA
    for i in range(20):
        clk.t += 1 / FPS; ar.update((x0 + 0.1 + 0.01 * i, y0 + 0.2), TWO, clk.t)
    assert ar.sheet.is_empty
    for i in range(20):
        clk.t += 1 / FPS; ar.update((x0 + 0.1 + 0.01 * i, y0 + 0.3), POINT, clk.t)
    assert not ar.sheet.is_empty and ar.sheet.strokes == 1


def test_no_scribble_right_after_opening_the_sheet():
    ar = ARPanel(pen_mode="point"); clk = Clock()
    clk.run(ar, centre(LAUNCHER), POINT, 0.8)
    tile = centre(button(ar, "tool:sheet").rect)
    clk.run(ar, tile, POINT, 0.85)                 # opens the sheet, finger still pointing
    assert ar.view == "sheet"
    clk.run(ar, (0.4, 0.6), POINT, 0.2)            # within the block window
    assert ar.sheet.is_empty


def test_toolbar_colour_eraser_clear_save_close(tmp_path):
    ar = ARPanel(save_dir=str(tmp_path), pen_mode="point"); clk = Clock(); open_sheet(ar, clk)
    clk.run(ar, centre(button(ar, "color:red").rect), TWO, 0.8)
    assert ar.sheet.color_name == "red"
    clk.run(ar, centre(button(ar, "save").rect), TWO, 0.8)
    assert not list(tmp_path.glob("*.png"))         # empty sheet is not saved
    clk.run(ar, (0.3, 0.6), POINT, 0.5)             # draw a dot/line
    assert not ar.sheet.is_empty
    clk.run(ar, centre(button(ar, "save").rect), TWO, 0.8)
    saved = list(tmp_path.glob("*.png")); assert len(saved) == 1
    clk.run(ar, centre(button(ar, "eraser").rect), TWO, 0.8)
    assert ar.sheet.eraser
    clk.run(ar, centre(button(ar, "clear").rect), TWO, 0.5)
    assert not ar.sheet.is_empty                     # clear needs a longer hold
    clk.run(ar, centre(button(ar, "clear").rect), TWO, 0.8)
    assert ar.sheet.is_empty
    clk.run(ar, (0.3, 0.6), POINT, 0.4)
    clk.run(ar, centre(button(ar, "close").rect), TWO, 0.8)
    assert ar.view == "closed" and not ar.active


def test_hand_lost_lifts_pen_so_strokes_do_not_join():
    ar = ARPanel(pen_mode="point"); clk = Clock(); open_sheet(ar, clk)
    clk.run(ar, (0.3, 0.5), POINT, 0.3)
    clk.run(ar, None, Gesture.NONE, 0.2, hand_present=False)
    clk.run(ar, (0.7, 0.8), POINT, 0.3)
    assert ar.sheet.strokes == 2


def test_disabled_panel_is_inert():
    ar = ARPanel(enabled=False); clk = Clock()
    assert clk.run(ar, centre(LAUNCHER), POINT, 2.0) is False
    assert ar.buttons() == []


@pytest.mark.parametrize("view", ["closed", "menu", "sheet"])
def test_render_all_views(view):
    pytest.importorskip("cv2")
    ar = ARPanel(pen_mode="point"); clk = Clock()
    if view != "closed": clk.run(ar, centre(LAUNCHER), POINT, 0.8)
    if view == "sheet":
        clk.run(ar, centre(button(ar, "tool:sheet").rect), POINT, 0.8); clk.run(ar, (0.3, 0.6), POINT, 0.5)
    for shape in ((480, 640, 3), (720, 1280, 3)):
        frame = np.full(shape, 90, np.uint8)
        ar.render(frame, clk.t)
        assert frame.shape == shape and frame.dtype == np.uint8


PINCHED, OPEN = 0.12, 0.60   # thumb-index ratios (threshold 0.28)


def stroke(ar, clk, pts, ratio, pose=Gesture.PINCH):
    for p in pts:
        clk.t += 1 / FPS; ar.update(p, pose, clk.t, pinch=ratio, thumb=p)


def test_pinch_mode_is_default_and_pointing_does_not_draw():
    ar = ARPanel(); clk = Clock(); open_sheet(ar, clk)
    assert ar.pen_mode == "pinch"
    stroke(ar, clk, [(0.2 + 0.01 * i, 0.5) for i in range(30)], OPEN, POINT)
    assert ar.sheet.is_empty


def test_pinch_draws_and_opening_ends_the_stroke():
    ar = ARPanel(); clk = Clock(); open_sheet(ar, clk)
    stroke(ar, clk, [(0.2 + 0.01 * i, 0.45) for i in range(20)], PINCHED)
    stroke(ar, clk, [(0.4, 0.45 + 0.01 * i) for i in range(20)], OPEN, POINT)   # open + move: no ink
    stroke(ar, clk, [(0.4 + 0.01 * i, 0.75) for i in range(20)], PINCHED)
    assert ar.sheet.strokes == 2
    c = ar.sheet.to_canvas((0.4, 0.6))            # the path travelled with the pinch open stays blank
    assert ar.sheet.mask[c[1], c[0]] == 0


def test_pinch_hysteresis_keeps_a_wobbly_stroke_in_one_piece():
    ar = ARPanel(); clk = Clock(); open_sheet(ar, clk)
    ratios = [PINCHED] * 5 + [0.33, 0.38, 0.30, 0.36] * 5 + [PINCHED] * 5   # drifts above 0.28, below 0.42
    for i, r in enumerate(ratios):
        clk.t += 1 / FPS; p = (0.2 + 0.01 * i, 0.5); ar.update(p, Gesture.PINCH, clk.t, pinch=r, thumb=p)
    assert ar.sheet.strokes == 1


def test_fist_never_draws_in_pinch_mode():
    ar = ARPanel(); clk = Clock(); open_sheet(ar, clk)
    stroke(ar, clk, [(0.3, 0.5 + 0.01 * i) for i in range(20)], PINCHED, Gesture.FIST)
    assert ar.sheet.is_empty


def test_default_menu_has_open_windows_paint_then_the_sheet():
    ar = _ARPanel(); clk = Clock()
    clk.run(ar, centre(LAUNCHER), POINT, 0.8)
    assert [b.id for b in ar.buttons() if b.id.startswith("tool:")] == ["tool:windows", "tool:paint", "tool:sheet"]


def open_ar_app(ar, clk):
    clk.run(ar, centre(LAUNCHER), POINT, 0.8)
    clk.run(ar, centre(button(ar, "tool:paint").rect), POINT, 0.8)
    clk.run(ar, (0.5, 0.5), Gesture.OPEN_PALM, 0.3)


def test_paint_tile_requests_an_ar_app_session():
    ar = _ARPanel(); clk = Clock(); open_ar_app(ar, clk)
    assert ar.view == "app" and ar.app == "paint" and ar.active
    assert ar.pop_requests() == ["app:paint"] and ar.pop_requests() == []
    assert [b.id for b in ar.buttons()] == ["close_app"]          # only our close button over the app


def test_ar_app_never_captures_the_hand_using_the_app():
    ar = _ARPanel(); clk = Clock(); open_ar_app(ar, clk)
    for pose in (Gesture.PINCH, POINT, TWO, Gesture.OPEN_PALM):
        assert clk.run(ar, (0.5, 0.5), pose, 0.5) is False        # the air mouse drives the app
    assert ar.view == "app"


def test_close_button_needs_point_and_hold_and_ends_the_session():
    ar = _ARPanel(); clk = Clock(); open_ar_app(ar, clk)
    close = centre(button(ar, "close_app").rect)
    assert clk.run(ar, close, Gesture.PINCH, 1.5) is False and ar.view == "app"   # a pinch there is not a touch
    assert clk.run(ar, close, POINT, 0.3) is True                  # resting on CLOSE holds the cursor
    clk.run(ar, close, POINT, 0.6)
    assert ar.view == "closed" and ar.app is None


def test_hidden_preview_makes_panel_ignore_the_hand():
    ar = _ARPanel(); clk = Clock()
    assert clk.run(ar, centre(LAUNCHER), POINT, 2.0, interactive=False) is False
    assert ar.view == "closed"


def test_unknown_tools_in_config_are_ignored():
    assert [n for n, _ in _ARPanel(tools=["nope", "sheet"]).tools] == ["sheet"]
    assert [n for n, _ in _ARPanel(tools=[]).tools] == ["windows", "paint", "sheet"]


THUMB = np.full((90, 160, 3), 200, np.uint8)


def open_picker(ar, clk, n_windows):
    ar.picker_items = [(1000 + i, f"Window {i}", "app.exe", THUMB if i % 2 == 0 else None) for i in range(n_windows)]
    clk.run(ar, centre(LAUNCHER), POINT, 0.8)
    clk.run(ar, centre(button(ar, "tool:windows").rect), POINT, 0.8)
    clk.run(ar, (0.5, 0.2), Gesture.OPEN_PALM, 0.3)
    assert ar.view == "picker"


def test_picker_shows_six_tiles_per_page_and_pages():
    ar = _ARPanel(); clk = Clock(); open_picker(ar, clk, 8)
    tiles = [b for b in ar.buttons() if b.id.startswith("win:")]
    assert len(tiles) == 6 and ar.picker_pages == 2
    clk.run(ar, centre(button(ar, "page_next").rect), POINT, 0.8)
    assert [b.id for b in ar.buttons() if b.id.startswith("win:")] == ["win:1006", "win:1007"]
    assert "page_next" in [b.id for b in ar.buttons()]


def test_single_page_has_no_paging_buttons_and_tiles_do_not_overlap():
    ar = _ARPanel(); clk = Clock(); open_picker(ar, clk, 5)
    ids = [b.id for b in ar.buttons()]
    assert "page_next" not in ids and "launcher" not in ids and "picker_close" in ids
    tiles = [b.rect for b in ar.buttons() if b.id.startswith("win:")]
    for i, a in enumerate(tiles):
        for b in tiles[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_holding_a_window_tile_takes_it_into_ar():
    ar = _ARPanel(); clk = Clock(); open_picker(ar, clk, 3)
    clk.run(ar, centre(button(ar, "win:1001").rect), POINT, 0.8)
    assert ar.view == "app" and ar.app == "Window 1"
    assert ar.pop_requests() == ["window:1001"]


def test_picker_close_and_capture():
    ar = _ARPanel(); clk = Clock(); open_picker(ar, clk, 2)
    assert clk.run(ar, (0.5, 0.5), Gesture.OPEN_PALM, 0.3) is True     # the hand belongs to the picker
    clk.run(ar, centre(button(ar, "picker_close").rect), POINT, 0.8)
    assert ar.view == "closed"


def test_picker_renders_with_and_without_thumbnails():
    pytest.importorskip("cv2")
    ar = _ARPanel(); clk = Clock(); open_picker(ar, clk, 8)
    clk.run(ar, centre(button(ar, "win:1000").rect), POINT, 0.3)      # hovered tile (lifted)
    frame = np.full((480, 640, 3), 90, np.uint8); ar.render(frame, clk.t)
    assert frame.std() > 5
    ar.picker_items = []; frame = np.full((480, 640, 3), 90, np.uint8); ar.render(frame, clk.t)


def test_finger_left_on_the_menu_tile_does_not_pick_a_window():
    """Seen live: the picker opened under a resting finger and the tile beneath was picked 0.7 s later."""
    ar = _ARPanel(); clk = Clock()
    ar.picker_items = [(1000 + i, f"Window {i}", "app.exe", THUMB) for i in range(6)]
    clk.run(ar, centre(LAUNCHER), POINT, 0.8)
    spot = centre(button(ar, "tool:windows").rect)
    clk.run(ar, spot, POINT, 3.0)                     # keep pointing at the same place for 3 s
    assert ar.view == "picker" and ar.pop_requests() == []
    under = next(b.id for b in ar.buttons() if b.contains(spot))
    clk.run(ar, (0.5, 0.2), Gesture.OPEN_PALM, 0.2)   # lift / move away, then come back: now it counts
    clk.run(ar, centre(button(ar, under).rect), POINT, 0.8)
    assert ar.pop_requests() == [f"window:{under.split(':')[1]}"]


def test_paste_rounded_keeps_background_in_corners_only():
    from visual_agent.ar_panel import _paste_rounded
    dst = np.zeros((60, 80, 3), np.uint8); src = np.full_like(dst, 255)
    _paste_rounded(dst, src, 12)
    assert dst[0, 0].sum() == 0 and dst[59, 79].sum() == 0 and dst[0, 79].sum() == 0 and dst[59, 0].sum() == 0
    assert (dst[12:48] == 255).all() and (dst[:, 12:68] == 255).all()
