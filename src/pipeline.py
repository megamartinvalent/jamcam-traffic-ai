import csv
import json
import logging
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import requests
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "data" / "images"
CSV_FILE = ROOT / "data" / "history.csv"
GRAPH_FILE = ROOT / "data" / "graph.png"
DB_FILE = ROOT / "data" / "captures.db"
CAMERAS = json.loads((ROOT / "cameras.json").read_text())
NAMES = {c["id"]: c["name"] for c in CAMERAS}
VEHICLES = {"car", "motorcycle", "bus", "truck"}
INTERVAL = 300
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(ROOT / "data" / "pipeline.log"),
              logging.StreamHandler()],
)
log = logging.getLogger(__name__)


def collect() -> list[Path]:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE)
    conn.execute("""CREATE TABLE IF NOT EXISTS captures (
        id INTEGER PRIMARY KEY, camera_id TEXT, captured_at TEXT,
        file_path TEXT, bytes INTEGER)""")
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    saved = []
    for cam in CAMERAS:
        try:
            r = requests.get(cam["imageUrl"], timeout=10)
            if r.status_code != 200:
                log.warning("camera %s HTTP %s", cam["id"], r.status_code)
                continue
        except requests.RequestException as exc:
            log.warning("camera %s failed: %s", cam["id"], exc)
            continue
        path = IMAGE_DIR / f"{cam['id']}_{stamp}.jpg"
        path.write_bytes(r.content)
        conn.execute("INSERT INTO captures (camera_id, captured_at, file_path, bytes)"
                     " VALUES (?, ?, ?, ?)",
                     (cam["id"], now.isoformat(), str(path), len(r.content)))
        saved.append(path)
    conn.commit()
    conn.close()
    return saved


def detect(model, images) -> list[list]:
    rows = []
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
        rows.append([stamp, NAMES.get(camera_id, camera_id), total,
                     counts["car"], counts["bus"], counts["truck"],
                     counts["motorcycle"], f"{density:.3f}", score])
    return rows


def append_csv(rows):
    new = not CSV_FILE.exists()
    with CSV_FILE.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["timestamp", "camera", "vehicles", "cars", "buses",
                             "trucks", "motorcycles", "density", "score"])
        writer.writerows(rows)


def draw():
    totals = defaultdict(int)
    per_camera = defaultdict(list)
    with CSV_FILE.open() as f:
        for row in csv.DictReader(f):
            t = datetime.strptime(row["timestamp"], "%Y%m%dT%H%M%SZ")
            totals[t] += int(row["vehicles"])
            per_camera[row["camera"]].append((t, int(row["vehicles"]), int(row["score"])))
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    times = sorted(totals)
    ax1.plot(times, [totals[t] for t in times], marker="o", linewidth=2)
    ax1.fill_between(times, [totals[t] for t in times], alpha=0.15)
    ax1.set_ylabel("vehicles (17 cameras)")
    ax1.set_title("JamCam Traffic AI — London vehicle counts")
    ax1.grid(alpha=0.3)
    for camera, points in sorted(per_camera.items()):
        points.sort()
        ax2.plot([p[0] for p in points], [p[1] for p in points],
                 marker=".", label=camera, alpha=0.8)
    ax2.set_ylabel("vehicles per camera")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7, ncol=3, loc="upper left")
    for camera, points in sorted(per_camera.items()):
        points.sort()
        ax3.plot([p[0] for p in points], [p[2] for p in points],
                 marker=".", label=camera, alpha=0.8)
    ax3.set_ylabel("congestion score 0-100")
    ax3.set_ylim(0, 100)
    ax3.grid(alpha=0.3)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.tight_layout()
    fig.savefig(GRAPH_FILE, dpi=150)
    plt.close(fig)


def main():
    model = YOLO("yolov8m.pt")
    log.info("pipeline running: collect -> detect -> graph every 5 min")
    while True:
        try:
            images = collect()
            rows = detect(model, images)
            append_csv(rows)
            draw()
            total = sum(r[2] for r in rows)
            log.info("captured %s, %s vehicles, graph updated", len(images), total)
        except Exception:
            log.exception("cycle failed, retrying next interval")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
