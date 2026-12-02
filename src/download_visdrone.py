"""Download VisDrone2019-DET via Ultralytics and record its source and size.

Data lands in Ultralytics' DATASETS_DIR (``<repo>/datasets`` when run from the repo root),
which is git-ignored.
"""

from datetime import datetime, timezone
from pathlib import Path

from ultralytics.data.utils import check_det_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def count_images(folder: Path) -> int:
    """Count image files directly inside a folder."""
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def download() -> dict:
    """Download and convert VisDrone to YOLO format if it is not already present.

    Returns:
        Dataset dict from Ultralytics with absolute split paths, e.g.
        ``{"path": ".../VisDrone", "train": ".../images/train", "names": {0: "pedestrian", ...}}``.
    """
    return check_det_dataset("VisDrone.yaml", autodownload=True)


def main() -> None:
    """Download VisDrone and write a source log to docs/visdrone-download.txt."""
    data = download()
    lines = [
        "Source: VisDrone2019-DET (https://github.com/VisDrone/VisDrone-Dataset)",
        "Downloaded via: ultralytics check_det_dataset('VisDrone.yaml')",
        f"Date (UTC): {datetime.now(timezone.utc):%Y-%m-%d %H:%M}",
        f"Root: {data['path']}",
        f"Classes: {data['names']}",
    ]
    for split in ("train", "val", "test"):
        if data.get(split):
            folder = Path(data[split])
            lines.append(f"{split}: {count_images(folder)} images ({folder})")

    out = REPO_ROOT / "docs" / "visdrone-download.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
