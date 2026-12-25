import json
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "data" / "images"
CAMERAS_FILE = ROOT / "cameras.json"
VEHICLES = {"car", "motorcycle", "bus", "truck"}
COUNT_CAP = 25
DENSITY_CAP = 0.35


def newest_per_camera() -> dict[str, Path]:
    newest: dict[str, Path] = {}
    for img in sorted(IMAGE_DIR.glob("*.jpg")):
        newest[img.name.rsplit("_", 1)[0]] = img
    return newest


def main() -> None:
    names = {c["id"]: c["name"] for c in json.loads(CAMERAS_FILE.read_text())}
    model = YOLO("yolov8m.pt")

    rows = []
    for camera_id, img in sorted(newest_per_camera().items()):
        result = model(img, verbose=False, conf=0.15, imgsz=1280)[0]
        h, w = result.orig_shape
        counts = Counter()
        box_area = 0.0
        for cls, xyxy in zip(result.boxes.cls, result.boxes.xyxy):
            label = result.names[int(cls)]
            if label not in VEHICLES:
                continue
            counts[label] += 1
            x1, y1, x2, y2 = (float(v) for v in xyxy)
            box_area += (x2 - x1) * (y2 - y1)
        density = box_area / (w * h)
        total = sum(counts.values())
        score = round(100 * (0.5 * min(total / COUNT_CAP, 1)
                             + 0.5 * min(density / DENSITY_CAP, 1)))
        rows.append((score, names.get(camera_id, camera_id), total, counts, density))

    for score, name, total, counts, density in sorted(rows, reverse=True):
        detail = ", ".join(f"{n} {k}" for k, n in counts.most_common()) or "none"
        print(f"{score:3d}/100  {name:45s} {total:2d} vehicles ({detail}), "
              f"road coverage {density:.0%}")


if __name__ == "__main__":
    main()
