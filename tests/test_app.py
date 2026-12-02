import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from app import CongestionAlert, count_by_class


def test_count_by_class():
    assert count_by_class([0, 0, 1, 2.0]) == [2, 1, 1]


def test_alert_without_debounce_follows_threshold():
    alert = CongestionAlert(threshold=10, min_frames=1)
    assert [alert.update(c) for c in [5, 12, 3]] == [False, True, False]


def test_alert_needs_consecutive_frames_to_turn_on():
    alert = CongestionAlert(threshold=10, min_frames=3)
    assert [alert.update(c) for c in [12, 12, 5, 12, 12, 12]] == [False, False, False, False, False, True]


def test_alert_ignores_single_low_frame_when_on():
    alert = CongestionAlert(threshold=10, min_frames=2)
    states = [alert.update(c) for c in [12, 12, 5, 12, 5, 5]]
    assert states == [False, True, True, True, True, False]


def test_fit_size_shrinks_portrait_4k_to_fit_height():
    from app import fit_size

    assert fit_size(2160, 3840) == (540, 960)


def test_fit_size_never_upscales():
    from app import fit_size

    assert fit_size(640, 480) == (640, 480)
