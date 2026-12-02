"""Box matching, recall/precision and count error at any confidence threshold.

Greedy matching processes predictions by descending confidence, so whether a prediction is a
true positive depends only on higher-confidence predictions. We therefore match once at a low
confidence floor and read off metrics for every higher threshold without re-matching.
"""

from pathlib import Path

import numpy as np


def xywhn_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert normalized ``cx, cy, w, h`` boxes of shape (N, 4) to ``x1, y1, x2, y2``."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    half = boxes[:, 2:] / 2
    return np.hstack([boxes[:, :2] - half, boxes[:, :2] + half])


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between xyxy boxes ``a`` (N, 4) and ``b`` (M, 4); returns (N, M)."""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def match_tp(
    gt_cls: np.ndarray, gt_xyxy: np.ndarray, pr_cls: np.ndarray, pr_conf: np.ndarray,
    pr_xyxy: np.ndarray, iou_thr: float = 0.5,
) -> np.ndarray:
    """Greedily match predictions to same-class ground truth boxes.

    Returns:
        Boolean array aligned with the predictions; ``True`` marks a true positive.
    """
    is_tp = np.zeros(len(pr_cls), dtype=bool)
    if len(pr_cls) == 0 or len(gt_cls) == 0:
        return is_tp
    ious = iou_matrix(pr_xyxy, gt_xyxy)
    ious[pr_cls[:, None] != gt_cls[None, :]] = 0
    used = np.zeros(len(gt_cls), dtype=bool)
    for i in np.argsort(-pr_conf, kind="stable"):
        cand = np.flatnonzero(~used & (ious[i] >= iou_thr))
        if cand.size:
            used[cand[np.argmax(ious[i, cand])]] = True
            is_tp[i] = True
    return is_tp


def load_gt(label_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a YOLO label file into ``(classes, xyxy_boxes)``; missing file means no boxes."""
    if not label_path.exists() or not label_path.read_text().strip():
        return np.zeros(0, dtype=int), np.zeros((0, 4))
    arr = np.loadtxt(label_path, ndmin=2)
    return arr[:, 0].astype(int), xywhn_to_xyxy(arr[:, 1:5])


def make_record(image: Path, gt: tuple, pr_cls, pr_conf, pr_xyxy, n_cls: int, iou_thr: float = 0.5) -> dict:
    """Bundle one image's matched predictions and ground-truth counts for threshold sweeps."""
    gt_cls, gt_xyxy = gt
    pr_cls, pr_conf = np.asarray(pr_cls, dtype=int), np.asarray(pr_conf, dtype=float)
    pr_xyxy = np.asarray(pr_xyxy, dtype=float).reshape(-1, 4)
    return {
        "image": Path(image),
        "cls": pr_cls,
        "conf": pr_conf,
        "xyxyn": pr_xyxy,
        "tp": match_tp(gt_cls, gt_xyxy, pr_cls, pr_conf, pr_xyxy, iou_thr),
        "gt_counts": np.bincount(gt_cls, minlength=n_cls)[:n_cls],
    }


def scores_at(records: list[dict], conf: float, n_cls: int) -> dict:
    """Compute per-class recall/precision and mean relative count error at one threshold.

    Returns:
        ``{"conf": 0.25, "recall": [r_motor, r_car, r_large], "precision": [...],
        "count_err": 0.18, "per_image_err": [...]}``; count error is
        ``|predicted vehicles - true vehicles| / true vehicles`` averaged over images.
    """
    tp, n_gt, n_pr, errs = np.zeros(n_cls), np.zeros(n_cls), np.zeros(n_cls), []
    for r in records:
        keep = r["conf"] >= conf
        for c in range(n_cls):
            sel = keep & (r["cls"] == c)
            tp[c] += r["tp"][sel].sum()
            n_pr[c] += sel.sum()
        n_gt += r["gt_counts"]
        total = r["gt_counts"].sum()
        errs.append(abs(int(keep.sum()) - int(total)) / max(int(total), 1))
    return {
        "conf": conf,
        "recall": (tp / np.maximum(n_gt, 1)).tolist(),
        "precision": (tp / np.maximum(n_pr, 1)).tolist(),
        "count_err": float(np.mean(errs)) if errs else 0.0,
        "per_image_err": errs,
    }


def choose_conf(sweep: list[dict], min_recall: float, cls_idx: int = 0) -> dict:
    """Pick the threshold with the lowest count error among those meeting the recall target.

    Falls back to the lowest count error overall when no threshold reaches ``min_recall``.
    """
    ok = [s for s in sweep if s["recall"][cls_idx] >= min_recall]
    return min(ok or sweep, key=lambda s: s["count_err"])


def collect_records(model, image_dir: Path, imgsz: int, n_cls: int, conf_floor: float = 0.05) -> list[dict]:
    """Run a YOLO model over a split folder and build match records against its labels.

    Args:
        model: Ultralytics ``YOLO`` instance.
        image_dir: ``.../images/<split>``; labels are read from ``.../labels/<split>``.
        imgsz: Inference image size.
        n_cls: Number of classes.
        conf_floor: Lowest confidence kept; thresholds below it cannot be evaluated.
    """
    label_dir = image_dir.parent.parent / "labels" / image_dir.name
    records = []
    # Pass the folder, not a list: a list source is sent to the GPU as ONE batch (OOM on 1000+ images).
    preds = model.predict(
        source=str(image_dir), conf=conf_floor, imgsz=imgsz, batch=16, stream=True, verbose=False, max_det=1000
    )
    for res in preds:
        path = Path(res.path)
        boxes = res.boxes
        records.append(make_record(
            path, load_gt(label_dir / f"{path.stem}.txt"),
            boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.xyxyn.cpu().numpy(), n_cls,
        ))
    return records
