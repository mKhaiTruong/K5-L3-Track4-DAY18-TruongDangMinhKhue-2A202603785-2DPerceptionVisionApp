import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import build_dataset as bd


def test_group_of_takes_scene_prefix():
    assert bd.group_of("0000002_00005_d_0000014") == "0000002"


def test_remap_lines_merges_vehicles_and_drops_people():
    raw = ["0 .5 .5 .1 .1", "9 .1 .1 .1 .1", "4 .2 .2 .1 .1", "8 .3 .3 .1 .1", "1 .4 .4 .1 .1"]
    assert bd.remap_lines(raw) == ["0 .1 .1 .1 .1", "1 .2 .2 .1 .1", "2 .3 .3 .1 .1"]


def test_split_of_group_is_deterministic():
    assert bd.split_of_group("0000123", 0.15) == bd.split_of_group("0000123", 0.15)


def test_check_disjoint_raises_on_shared_scene():
    rows = [{"group": "a", "split": "train"}, {"group": "a", "split": "test"}]
    with pytest.raises(ValueError):
        bd.check_disjoint(rows)


def _row(group: str, name: str) -> dict:
    return {"group": group, "image": Path(f"{name}.jpg")}


def test_assign_splits_drops_test_scenes_seen_in_trainval():
    trainval = [_row("s1", "s1_a"), _row("s2", "s2_a")]
    test_pool = [_row("s1", "s1_t"), _row("s9", "s9_t")]
    rows = bd.assign_splits(trainval, test_pool, val_frac=0.5, test_size=10, max_train=None, seed=0)
    test_groups = {r["group"] for r in rows if r["split"] == "test"}
    assert test_groups == {"s9"}


def test_scan_pool_filters_images_with_few_vehicles(tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    for stem, n in [("0000001_a", 3), ("0000002_b", 1)]:
        (tmp_path / "images" / "val" / f"{stem}.jpg").write_bytes(b"")
        (tmp_path / "labels" / "val" / f"{stem}.txt").write_text("9 .5 .5 .1 .1\n" * n)
    rows, total = bd.scan_pool(tmp_path, "val", min_vehicles=2)
    assert total == 2
    assert [r["group"] for r in rows] == ["0000001"]
    assert rows[0]["motor"] == 3
