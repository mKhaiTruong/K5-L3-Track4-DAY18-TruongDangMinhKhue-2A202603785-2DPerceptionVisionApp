"""Fine-tune YOLO on the curated dataset and copy weights and logs out of runs/."""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Train, then copy best.pt to models/final.pt and results.csv to docs/train-log.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "datasets" / "drone3" / "data.yaml")
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="e.g. 0 or cpu; default lets Ultralytics choose")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
        project=str(REPO_ROOT / "runs"), name="drone3", exist_ok=True, seed=0, deterministic=True,
    )
    save_dir = Path(model.trainer.save_dir)

    (REPO_ROOT / "models").mkdir(exist_ok=True)
    shutil.copy2(save_dir / "weights" / "best.pt", REPO_ROOT / "models" / "final.pt")
    shutil.copy2(save_dir / "results.csv", REPO_ROOT / "docs" / "train-log.csv")
    shutil.copy2(save_dir / "args.yaml", REPO_ROOT / "docs" / "train-args.yaml")
    print(f"Saved models/final.pt, docs/train-log.csv, docs/train-args.yaml (from {save_dir})")


if __name__ == "__main__":
    main()
