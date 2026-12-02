"""DroneCount app: count vehicles per frame and raise a congestion alert.

Usage:
    python src/app.py --source path/to/image_or_folder          # still images
    python src/app.py --source clip.mp4 --min-frames 15         # video, debounced alert
Outputs annotated images or video plus a per-frame CSV in --out (default docs/demo/).
"""

import argparse
import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NAMES = ["motor", "car", "large"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


class CongestionAlert:
    """Debounced congestion alarm driven by per-frame vehicle counts.

    The alert turns ON only after ``min_frames`` consecutive frames with ``count >= threshold``
    and turns OFF only after ``min_frames`` consecutive frames below it, so a single noisy
    frame cannot make the alarm flicker.

    Args:
        threshold: Vehicle count that means "congested".
        min_frames: Consecutive frames needed to switch state (1 = no debouncing).
    """

    def __init__(self, threshold: int, min_frames: int = 1):
        self.threshold = threshold
        self.min_frames = max(1, min_frames)
        self.active = False
        self._streak = 0

    def update(self, count: int) -> bool:
        """Feed one frame's vehicle count and return whether the alert is active."""
        wants_on = count >= self.threshold
        self._streak = self._streak + 1 if wants_on != self.active else 0
        if self._streak >= self.min_frames:
            self.active, self._streak = wants_on, 0
        return self.active


def count_by_class(cls_ids, n_cls: int = len(NAMES)) -> list[int]:
    """Count detections per class id, e.g. ``[0, 0, 1] -> [2, 1, 0]``."""
    counts = [0] * n_cls
    for c in cls_ids:
        counts[int(c)] += 1
    return counts


def annotate(result, counts: list[int], alert: bool):
    """Draw boxes, per-class counts and the alert banner on one frame; returns a BGR image."""
    import cv2

    img = result.plot(labels=False, line_width=1)
    text = " | ".join(f"{n}: {c}" for n, c in zip(NAMES, counts)) + f" | total: {sum(counts)}"
    cv2.rectangle(img, (0, 0), (img.shape[1], 60), (40, 40, 40), -1)
    cv2.putText(img, text, (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    if alert:
        h = img.shape[0]
        cv2.rectangle(img, (0, h - 70), (img.shape[1], h), (0, 0, 200), -1)
        cv2.putText(img, "CONGESTION ALERT", (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    return img


def run(
    source: Path, weights: Path, conf: float, threshold: int, min_frames: int, imgsz: int, out: Path,
    show: bool = False, vid_stride: int = 1,
) -> Path:
    """Run detection + counting + alerting over an image, a folder of images or a video.

    Args:
        show: Also display frames live in a window (press ``q`` to stop early).
        vid_stride: Process every n-th video frame (2 halves the work on 50 fps video).

    Returns:
        Path of the per-frame CSV (columns: frame, motor, car, large, total, alert).
    """
    import time

    import cv2
    from ultralytics import YOLO

    model = YOLO(str(weights))
    alert = CongestionAlert(threshold, min_frames)
    out.mkdir(parents=True, exist_ok=True)
    is_video = source.suffix.lower() in VIDEO_EXTS

    writer, rows = None, []
    # Folder/file path (not a list) so Ultralytics streams frames instead of batching everything at once.
    preds = model.predict(source=str(source), conf=conf, imgsz=imgsz, stream=True, verbose=False, max_det=1000,
                          vid_stride=vid_stride)
    tick = time.perf_counter()
    for i, res in enumerate(preds):
        counts = count_by_class(res.boxes.cls.tolist())
        active = alert.update(sum(counts))
        frame = annotate(res, counts, active)
        if show:
            now = time.perf_counter()
            fps, tick = 1 / max(now - tick, 1e-6), now
            view = frame.copy()
            cv2.putText(view, f"{fps:.1f} FPS", (view.shape[1] - 230, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
            scale = min(1280 / view.shape[1], 720 / view.shape[0])  # fit landscape and portrait screens
            if scale < 1:
                view = cv2.resize(view, (int(view.shape[1] * scale), int(view.shape[0] * scale)))
            cv2.imshow("DroneCount", view)
            if cv2.waitKey(1 if is_video else 800) & 0xFF == ord("q"):
                break
        name = Path(res.path).stem if not is_video else f"frame{i:05d}"
        rows.append([name, *counts, sum(counts), int(active)])
        if is_video:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out / f"{source.stem}_out.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
            writer.write(frame)
        else:
            cv2.imwrite(str(out / f"{name}_out.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    csv_path = out / f"{source.stem}_counts.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["frame", *NAMES, "total", "alert"], *rows])
    n_alert = sum(r[-1] for r in rows)
    print(f"{len(rows)} frames | alert on {n_alert} | saved to {out}")
    return csv_path


def main() -> None:
    """Parse CLI args and run the app."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "models" / "final.pt")
    parser.add_argument("--conf", type=float, default=None, help="default: models/conf.txt (chosen on val)")
    parser.add_argument("--threshold", type=int, default=40, help="vehicles per frame that mean congestion")
    parser.add_argument("--min-frames", type=int, default=1, help="consecutive frames to switch alert state")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "demo")
    parser.add_argument("--show", action="store_true", help="display frames live (press q to stop)")
    parser.add_argument("--vid-stride", type=int, default=1, help="process every n-th video frame")
    args = parser.parse_args()

    conf = args.conf if args.conf is not None else float((REPO_ROOT / "models" / "conf.txt").read_text().strip())
    run(args.source, args.weights, conf, args.threshold, args.min_frames, args.imgsz, args.out, args.show, args.vid_stride)


if __name__ == "__main__":
    main()
