import pytest

from seti_rf.cyberether import CLASSIFICATION_COLORS, DEFAULT_COLOR, ScrollingWaterfall

WATERFALL = ScrollingWaterfall(rows=100, columns=200, row_s=0.01, low_mhz=1000.0, high_mhz=1200.0)


def test_newest_row_ends_at_the_bottom_and_older_rows_scroll_up():
    assert WATERFALL.row(5.0, 5.0) == 100
    assert WATERFALL.row(5.0, 4.5) == pytest.approx(50)
    assert WATERFALL.column(1000.0) == 0
    assert WATERFALL.column(1150.0) == pytest.approx(150)


def test_box_covers_the_region_in_frame_pixels():
    box = WATERFALL.box(5.0, 4.5, 4.6, 1100.0, 1110.0, label="pulse")
    assert box == {"x": pytest.approx(100), "y": pytest.approx(50), "width": pytest.approx(10),
                   "height": pytest.approx(10), "color": DEFAULT_COLOR, "label": "pulse"}


def test_box_is_clipped_at_the_top_and_dropped_once_off_screen():
    box = WATERFALL.box(5.0, 3.95, 4.05, 1100.0, 1110.0)
    assert box["y"] == 0
    assert box["height"] == pytest.approx(5)
    assert WATERFALL.box(5.0, 3.0, 4.0, 1100.0, 1110.0) is None
    assert WATERFALL.box(5.0, 4.5, 4.6, 1300.0, 1400.0) is None


def test_flipped_columns_put_the_highest_frequency_first():
    flipped = ScrollingWaterfall(100, 200, 0.01, 1000.0, 1200.0, flipped=True)
    box = flipped.box(5.0, 4.5, 4.6, 1000.0, 1010.0)
    assert box["x"] == pytest.approx(190)
    assert box["width"] == pytest.approx(10)


def test_events_label_their_first_visible_region_and_use_classification_colors():
    events = [
        {"kind": "sweep", "classification": "unknown",
         "regions": [[3.0, 3.5, 1100.0, 1200.0], [4.5, 4.6, 1000.0, 1100.0], [4.6, 4.7, 1000.0, 1050.0]]},
        {"kind": "carrier", "classification": "human_made", "regions": [[4.9, 5.0, 1010.0, 1012.0]]},
        {"kind": "no_location", "classification": "unknown"},
    ]
    boxes = WATERFALL.boxes(5.0, events)
    assert [box.get("label") for box in boxes] == ["sweep", None, "carrier"]
    assert boxes[0]["color"] == CLASSIFICATION_COLORS["unknown"]
    assert boxes[2]["color"] == CLASSIFICATION_COLORS["human_made"]


def test_invalid_geometry_is_rejected():
    with pytest.raises(ValueError):
        ScrollingWaterfall(0, 10, 0.01, 1.0, 2.0)
    with pytest.raises(ValueError):
        ScrollingWaterfall(10, 10, 0.01, 2.0, 1.0)


@pytest.mark.parametrize("step", [-.5, .5])
def test_track_event_uses_signed_grid_and_matches_rounded_drift(step):
    from seti_rf.cyberether import track_event
    from seti_rf.triage import DriftCandidate, Grid

    grid = Grid(58900, 2, 100, step, 4, 5)
    hit = DriftCandidate(3, -2, 17, .4, .2, True)
    event = track_event(hit, grid, start_s=10)
    assert event["priority"] == "lower" and event["classification"] == "unknown"
    limits = sorted([100, 100 + 4 * step])
    view = ScrollingWaterfall(4, 5, 2, limits[0] - .25, limits[1] + .25, flipped=step < 0)
    boxes = view.boxes(18, [event])
    assert [(b["x"], b["y"], b["width"], b["height"]) for b in boxes] == [
        (3., 0., 1., 1.), (2., 1., 1., 2.), (1., 3., 1., 1.)]
