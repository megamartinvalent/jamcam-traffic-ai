import json
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "data" / "images"
ANNOTATED_DIR = ROOT / "data" / "annotated"
CAMERAS_FILE = ROOT / "cameras.json"


VEHICLES = {"car", "motorcycle", "bus", "truck"}


def newest_per_camera() -> dict[str, Path]:
    newest: dict[str, Path] = {}
    for img in sorted(IMAGE_DIR.glob("*.jpg")):
        camera_id = img.name.rsplit("_", 1)[0]
        newest[camera_id] = img
    return newest


def main() -> None:
    names = {c["id"]: c["name"] for c in json.loads(CAMERAS_FILE.read_text())}
    model = YOLO("yolov8m.pt")
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

    for camera_id, img in sorted(newest_per_camera().items()):
        result = model(img, verbose=False, conf=0.15, imgsz=1280)[0]
        counts = Counter(
            result.names[int(cls)]
            for cls in result.boxes.cls
            if result.names[int(cls)] in VEHICLES
        )
        total = sum(counts.values())
        detail = ", ".join(f"{n} {k}" for k, n in counts.most_common()) or "none"
        print(f"{names.get(camera_id, camera_id):45s} {total:2d} vehicles ({detail})")
        result.save(filename=str(ANNOTATED_DIR / img.name))


if __name__ == "__main__":
    main()
