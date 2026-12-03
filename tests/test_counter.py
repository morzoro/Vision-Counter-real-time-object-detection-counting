from vision.counter import LineCounter, count_by_label, segments_intersect
from vision.types import Detection


def det(tid, cx, cy, label="person", size=10):
    return Detection(tid, label, 0.9, (cx - size, cy - size, cx + size, cy + size))


def test_count_by_label():
    dets = [det(1, 0, 0), det(2, 5, 5), det(3, 9, 9, "car")]
    assert count_by_label(dets) == {"person": 2, "car": 1}


def test_segments_intersect():
    assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))
    assert not segments_intersect((0, 0), (1, 1), (5, 0), (5, 10))


def test_top_to_bottom_counts_in():
    lc = LineCounter((0, 100), (200, 100))
    for y in (80, 95, 105, 120):
        lc.update([det(1, 50, y)])
    assert lc.snapshot() == {"person": {"in": 1, "out": 0}}


def test_bottom_to_top_counts_out():
    lc = LineCounter((0, 100), (200, 100))
    events = []
    for y in (130, 110, 90):
        events += lc.update([det(7, 50, y, "car")])
    assert lc.snapshot() == {"car": {"in": 0, "out": 1}}
    assert events[0].direction == "out" and events[0].track_id == 7


def test_jitter_on_line_counted_once_per_direction():
    lc = LineCounter((0, 100), (200, 100))
    for y in (95, 105, 95, 105, 95, 105):
        lc.update([det(1, 50, y)])
    assert lc.snapshot()["person"] == {"in": 1, "out": 1}


def test_crossing_outside_segment_is_ignored():
    lc = LineCounter((0, 100), (100, 100))  # line only spans x 0..100
    for y in (80, 120):
        lc.update([det(1, 150, y)])
    assert lc.snapshot() == {}


def test_untracked_detections_are_ignored():
    lc = LineCounter((0, 100), (200, 100))
    for y in (80, 120):
        lc.update([det(None, 50, y)])
    assert lc.snapshot() == {}


def test_multiple_classes_and_reset():
    lc = LineCounter((0, 100), (200, 100))
    lc.update([det(1, 20, 90), det(2, 60, 90, "car")])
    lc.update([det(1, 20, 110), det(2, 60, 110, "car")])
    assert lc.snapshot() == {"person": {"in": 1, "out": 0}, "car": {"in": 1, "out": 0}}
    lc.reset()
    assert lc.snapshot() == {}


# ---- confirmation filter ----
from vision.confirm import ConfirmationFilter


def sure(tid, conf):
    return Detection(tid, "bottle", conf, (0, 0, 10, 10))


def test_needs_n_confident_frames_in_a_row():
    f = ConfirmationFilter(min_conf=0.7, min_frames=3)
    assert f.update([sure(1, 0.9)])[0] == []
    assert f.update([sure(1, 0.9)])[0] == []
    confirmed, pending = f.update([sure(1, 0.9)])
    assert [d.track_id for d in confirmed] == [1] and pending == []


def test_low_confidence_resets_streak_and_is_never_counted():
    f = ConfirmationFilter(min_conf=0.7, min_frames=2)
    f.update([sure(1, 0.9)])
    f.update([sure(1, 0.5)])          # streak broken
    assert f.update([sure(1, 0.9)])[0] == []
    for _ in range(10):
        confirmed, pending = f.update([sure(2, 0.4)])
        assert confirmed == [] and len(pending) == 1


def test_confirmed_object_survives_one_blurry_frame():
    f = ConfirmationFilter(min_conf=0.7, min_frames=2)
    f.update([sure(1, 0.9)]); f.update([sure(1, 0.9)])
    confirmed, _ = f.update([sure(1, 0.4)])
    assert [d.track_id for d in confirmed] == [1]


def test_line_counter_ignores_not_allowed_ids():
    lc = LineCounter((0, 100), (200, 100))
    lc.update([det(1, 50, 80)], allowed=set())
    lc.update([det(1, 50, 120)], allowed=set())
    assert lc.snapshot() == {}
