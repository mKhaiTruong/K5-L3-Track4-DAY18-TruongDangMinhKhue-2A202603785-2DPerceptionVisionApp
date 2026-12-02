"""Measure the FROZEN model + threshold once on the held-out test split.

Run this only after train.py and select_conf.py; do not change weights or conf afterwards.
"""

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

from metrics import collect_records, load_gt, scores_at

REPO_ROOT = Path(__file__).resolve().parents[1]
NAMES = ["motor", "car", "large"]


def draw_error(image: Path, label: Path, record: dict, conf: float, out: Path) -> None:
    """Save an image with ground truth (green), true positives (blue) and false positives (red)."""
    import cv2

    img = cv2.imread(str(image))
    h, w = img.shape[:2]
    gt_cls, gt_xyxy = load_gt(label)
    for box in gt_xyxy:
        x1, y1, x2, y2 = (box * [w, h, w, h]).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
    keep = record["conf"] >= conf
    for box, tp in zip(record["xyxyn"][keep], record["tp"][keep]):
        x1, y1, x2, y2 = (box * [w, h, w, h]).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 120, 0) if tp else (0, 0, 255), 1)
    text = f"gt={len(gt_cls)} pred={int(keep.sum())}"
    cv2.putText(img, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    scale = 1280 / max(w, 1)
    if scale < 1:
        img = cv2.resize(img, (1280, int(h * scale)))
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    """Evaluate on test and write docs/test-metrics.txt, docs/test-per-image.csv and docs/errors/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "models" / "final.pt")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "datasets" / "drone3")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--n-errors", type=int, default=5, help="worst images to save as error examples")
    args = parser.parse_args()

    conf = float((REPO_ROOT / "models" / "conf.txt").read_text().strip())
    model = YOLO(str(args.weights))
    test_dir = args.data_dir / "images" / "test"
    records = collect_records(model, test_dir, args.imgsz, len(NAMES), conf_floor=min(0.05, conf))
    s = scores_at(records, conf, len(NAMES))
    val = model.val(data=str(args.data_dir / "data.yaml"), split="test", imgsz=args.imgsz, verbose=False)

    lines = [
        f"Kết quả test: Recall motor = {s['recall'][0]:.3f}",
        f"Kết quả test: Count error = {s['count_err']:.3f}",
        f"test images: {len(records)} | conf (chosen on val): {conf} | IoU match: 0.5",
        *(f"{n}: recall={r:.3f} precision={p:.3f}" for n, r, p in zip(NAMES, s["recall"], s["precision"])),
        f"mAP50 (Ultralytics, conf-independent) = {val.box.map50:.3f}",
        f"mAP50-95 (Ultralytics) = {val.box.map:.3f}",
    ]
    docs = REPO_ROOT / "docs"
    (docs / "test-metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    rows = []
    for r, err in zip(records, s["per_image_err"]):
        keep = r["conf"] >= conf
        rows.append([r["image"].name, int(r["gt_counts"].sum()), int(keep.sum()), round(err, 3)])
    with open(docs / "test-per-image.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["image", "gt_vehicles", "pred_vehicles", "count_err"], *rows])

    err_dir = docs / "errors"
    err_dir.mkdir(exist_ok=True)
    worst = sorted(zip(records, s["per_image_err"]), key=lambda x: -x[1])[: args.n_errors]
    for r, _ in worst:
        label = args.data_dir / "labels" / "test" / f"{r['image'].stem}.txt"
        draw_error(r["image"], label, r, conf, err_dir / f"{r['image'].stem}.jpg")
    print("\n".join(lines))
    print(f"Saved {len(worst)} error images to docs/errors/")


if __name__ == "__main__":
    main()
