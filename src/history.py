import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "data" / "images"
OUT = ROOT / "data" / "history.csv"
CAMERAS_FILE = ROOT / "cameras.json"
VEHICLES = {"car", "motorcycle", "bus", "truck"}


def main() -> None:
    names = {c["id"]: c["name"] for c in json.loads(CAMERAS_FILE.read_text())}
    model = YOLO("yolov8m.pt")
    images = sorted(IMAGE_DIR.glob("*.jpg"))
    print(f"{len(images)} images")

    rows = []
    totals = defaultdict(int)
    for img in images:
        camera_id, stamp = img.name[:-4].rsplit("_", 1)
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
        total = sum(counts.values())
        density = box_area / (w * h)
        score = round(100 * (0.5 * min(total / 25, 1) + 0.5 * min(density / 0.35, 1)))
        rows.append([stamp, names.get(camera_id, camera_id), total,
                     counts["car"], counts["bus"], counts["truck"],
                     counts["motorcycle"], f"{density:.3f}", score])
        totals[stamp] += total

    with OUT.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "camera", "vehicles", "cars", "buses",
                         "trucks", "motorcycles", "density", "score"])
        writer.writerows(rows)

    print(f"wrote {OUT}")
    for stamp in sorted(totals):
        print(stamp, totals[stamp], "vehicles across 17 cameras")


if __name__ == "__main__":
    main()
