"""Curate VisDrone into a 3-class vehicle dataset, split by scene to avoid leakage.

Steps:
    1. Remap the 10 VisDrone classes to ``motor`` / ``car`` / ``large``; drop pedestrians.
    2. Keep only images with at least ``--min-vehicles`` vehicles (traffic scenes).
    3. VisDrone train+val pool -> our train/val by scene id (hash of filename prefix).
    4. VisDrone test-dev pool -> our test, minus any scene already in train/val,
       subsampled to ``--test-size`` images so every test image can be reviewed by hand.

Outputs:
    - ``<out>/images|labels/<split>/`` (images symlinked, labels rewritten) + ``<out>/data.yaml``
    - ``docs/manifest.csv``: one row per kept image (split, scene, per-class counts)
    - ``docs/data-stats.txt``: summary for the data card
"""

import argparse
import csv
import hashlib
import os
import random
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NAMES = ["motor", "car", "large"]
# VisDrone YOLO ids: 0 pedestrian, 1 people, 2 bicycle, 3 car, 4 van, 5 truck,
# 6 tricycle, 7 awning-tricycle, 8 bus, 9 motor. Ids not listed are dropped.
CLASS_MAP = {2: 0, 6: 0, 7: 0, 9: 0, 3: 1, 4: 1, 5: 2, 8: 2}
IMG_EXTS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")


def group_of(stem: str) -> str:
    """Return the scene/video id of a VisDrone image (filename prefix before the first ``_``)."""
    return stem.split("_", 1)[0]


def remap_lines(lines: list[str]) -> list[str]:
    """Map VisDrone YOLO label lines to the 3 vehicle classes, dropping other classes.

    Args:
        lines: YOLO label lines ``"cls cx cy w h"``.

    Returns:
        Remapped lines in the same format, e.g. ``["0 0.5 0.5 0.1 0.1"]``.
    """
    out = []
    for line in lines:
        parts = line.split()
        if parts and int(parts[0]) in CLASS_MAP:
            out.append(" ".join([str(CLASS_MAP[int(parts[0])]), *parts[1:]]))
    return out


def count_classes(lines: list[str]) -> list[int]:
    """Count boxes per new class id in remapped label lines."""
    counts = [0] * len(NAMES)
    for line in lines:
        counts[int(line.split()[0])] += 1
    return counts


def split_of_group(group: str, val_frac: float) -> str:
    """Assign a scene to ``train`` or ``val`` deterministically from a hash of its id."""
    bucket = int(hashlib.md5(group.encode()).hexdigest(), 16) % 1000
    return "val" if bucket < val_frac * 1000 else "train"


def check_disjoint(rows: list[dict]) -> None:
    """Ensure no scene appears in more than one split.

    Raises:
        ValueError: If a scene id is shared between splits (data leakage).
    """
    seen: dict[str, str] = {}
    for row in rows:
        prev = seen.setdefault(row["group"], row["split"])
        if prev != row["split"]:
            raise ValueError(f"scene {row['group']} in both {prev} and {row['split']}")


def scan_pool(src: Path, split: str, min_vehicles: int) -> tuple[list[dict], int]:
    """Read one VisDrone split and keep images with enough vehicles.

    Returns:
        ``(rows, n_total)``; each row holds ``image`` path, ``group``, ``source``,
        remapped ``lines`` and per-class counts, e.g. ``{"motor": 12, "car": 30, ...}``.
    """
    rows, total = [], 0
    for img in sorted((src / "images" / split).iterdir()):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        total += 1
        label = src / "labels" / split / f"{img.stem}.txt"
        raw = label.read_text().splitlines() if label.exists() else []
        lines = remap_lines(raw)
        if len(lines) < min_vehicles:
            continue
        row = {"image": img, "group": group_of(img.stem), "source": f"visdrone-{split}", "lines": lines}
        row.update(zip(NAMES, count_classes(lines)))
        rows.append(row)
    return rows, total


def assign_splits(
    trainval: list[dict], test_pool: list[dict], val_frac: float, test_size: int,
    max_train: int | None, seed: int,
) -> list[dict]:
    """Assign train/val by scene, pick a leakage-free test subset and optionally cap train.

    Returns:
        All kept rows with a ``split`` key set.
    """
    rng = random.Random(seed)
    for row in trainval:
        row["split"] = split_of_group(row["group"], val_frac)
    used = {row["group"] for row in trainval}
    test = [row for row in test_pool if row["group"] not in used]
    test = rng.sample(test, min(test_size, len(test)))
    for row in test:
        row["split"] = "test"
    train = [row for row in trainval if row["split"] == "train"]
    val = [row for row in trainval if row["split"] == "val"]
    if max_train and len(train) > max_train:
        train = rng.sample(train, max_train)
    rows = sorted(train + val + test, key=lambda r: (r["split"], r["image"].name))
    check_disjoint(rows)
    return rows


def link_or_copy(src: Path, dst: Path) -> None:
    """Symlink ``src`` to ``dst``, falling back to a copy where symlinks are not allowed."""
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def write_dataset(rows: list[dict], out: Path) -> None:
    """Materialize images, labels and data.yaml for Ultralytics under ``out``."""
    if out.exists():
        shutil.rmtree(out)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    for row in rows:
        img = row["image"]
        link_or_copy(img, out / "images" / row["split"] / img.name)
        (out / "labels" / row["split"] / f"{img.stem}.txt").write_text("\n".join(row["lines"]) + "\n")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n"
    )


def write_reports(rows: list[dict], totals: dict[str, int], docs: Path, args: argparse.Namespace) -> str:
    """Write docs/manifest.csv and docs/data-stats.txt; return the stats text."""
    docs.mkdir(exist_ok=True)
    with open(docs / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "split", "group", "source", *NAMES])
        for r in rows:
            writer.writerow([r["image"].name, r["split"], r["group"], r["source"], *(r[n] for n in NAMES)])
    lines = [
        f"Config: min_vehicles={args.min_vehicles} val_frac={args.val_frac} test_size={args.test_size} "
        f"max_train={args.max_train} seed={args.seed}",
        "Source images scanned: " + ", ".join(f"{k}={v}" for k, v in totals.items()),
        f"Kept after curation + split: {len(rows)}",
    ]
    for split in SPLITS:
        part = [r for r in rows if r["split"] == split]
        boxes = ", ".join(f"{n}={sum(r[n] for r in part)}" for n in NAMES)
        lines.append(f"{split}: {len(part)} images, {len({r['group'] for r in part})} scenes, boxes: {boxes}")
    text = "\n".join(lines) + "\n"
    (docs / "data-stats.txt").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    """Parse CLI args, build the curated dataset and write the reports."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=REPO_ROOT / "datasets" / "VisDrone")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "datasets" / "drone3")
    parser.add_argument("--min-vehicles", type=int, default=10)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-size", type=int, default=80)
    parser.add_argument("--max-train", type=int, default=None, help="cap train images for a faster run")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    totals, trainval, test_pool = {}, [], []
    for split in SPLITS:
        rows, totals[split] = scan_pool(args.src, split, args.min_vehicles)
        (test_pool if split == "test" else trainval).extend(rows)
    rows = assign_splits(trainval, test_pool, args.val_frac, args.test_size, args.max_train, args.seed)
    write_dataset(rows, args.out)
    print(write_reports(rows, totals, REPO_ROOT / "docs", args))
    print(f"data.yaml: {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
