"""Choose the confidence threshold on the VAL split only (test stays untouched)."""

import argparse
import csv
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from metrics import choose_conf, collect_records, scores_at

REPO_ROOT = Path(__file__).resolve().parents[1]
NAMES = ["motor", "car", "large"]


def main() -> None:
    """Sweep thresholds on val, write docs/val-conf-sweep.csv and models/conf.txt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "models" / "final.pt")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "datasets" / "drone3")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--min-recall", type=float, default=0.7, help="target recall for class motor")
    args = parser.parse_args()

    records = collect_records(YOLO(str(args.weights)), args.data_dir / "images" / "val", args.imgsz, len(NAMES))
    sweep = [scores_at(records, round(c, 2), len(NAMES)) for c in np.arange(0.05, 0.71, 0.05)]

    with open(REPO_ROOT / "docs" / "val-conf-sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["conf", *(f"recall_{n}" for n in NAMES), *(f"precision_{n}" for n in NAMES), "count_err"])
        for s in sweep:
            writer.writerow([s["conf"], *(f"{v:.3f}" for v in s["recall"] + s["precision"]), f"{s['count_err']:.3f}"])

    best = choose_conf(sweep, args.min_recall)
    (REPO_ROOT / "models" / "conf.txt").write_text(f"{best['conf']}\n")
    print(f"val images: {len(records)}")
    print(f"chosen conf={best['conf']} recall_motor={best['recall'][0]:.3f} count_err={best['count_err']:.3f}")


if __name__ == "__main__":
    main()
