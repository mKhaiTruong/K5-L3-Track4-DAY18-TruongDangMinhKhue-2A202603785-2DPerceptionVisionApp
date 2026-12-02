import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import metrics as m

BOX = [0.0, 0.0, 0.1, 0.1]
FAR = [0.5, 0.5, 0.6, 0.6]


def test_xywhn_to_xyxy():
    assert m.xywhn_to_xyxy([[0.5, 0.5, 0.2, 0.4]])[0].tolist() == pytest.approx([0.4, 0.3, 0.6, 0.7])


def test_iou_identical_and_disjoint():
    ious = m.iou_matrix(np.array([BOX]), np.array([BOX, FAR]))
    assert ious[0].tolist() == pytest.approx([1.0, 0.0])


def test_match_tp_one_gt_matches_only_highest_conf():
    is_tp = m.match_tp(np.array([0]), np.array([BOX]), np.array([0, 0]), np.array([0.3, 0.9]), np.array([BOX, BOX]))
    assert is_tp.tolist() == [False, True]


def test_match_tp_ignores_wrong_class():
    is_tp = m.match_tp(np.array([1]), np.array([BOX]), np.array([0]), np.array([0.9]), np.array([BOX]))
    assert is_tp.tolist() == [False]


def _record():
    gt = (np.array([0, 0]), np.array([BOX, FAR]))
    return m.make_record(Path("a.jpg"), gt, [0, 0, 1], [0.9, 0.2, 0.6], [BOX, FAR, FAR], n_cls=2)


def test_scores_at_changes_with_threshold():
    low = m.scores_at([_record()], 0.1, n_cls=2)
    high = m.scores_at([_record()], 0.5, n_cls=2)
    assert low["recall"][0] == 1.0 and low["count_err"] == pytest.approx(0.5)  # 3 preds vs 2 gt
    assert high["recall"][0] == 0.5 and high["count_err"] == 0.0  # 2 preds vs 2 gt


def test_choose_conf_prefers_recall_target_then_count_error():
    sweep = [
        {"conf": 0.1, "recall": [0.9], "count_err": 0.4},
        {"conf": 0.3, "recall": [0.75], "count_err": 0.2},
        {"conf": 0.5, "recall": [0.5], "count_err": 0.1},
    ]
    assert m.choose_conf(sweep, min_recall=0.7)["conf"] == 0.3
    assert m.choose_conf(sweep, min_recall=0.99)["conf"] == 0.5
