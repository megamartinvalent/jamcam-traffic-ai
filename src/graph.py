import argparse
import csv
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = ROOT / "data" / "history.csv"
OUT = ROOT / "data" / "graph.png"


def load():
    totals = defaultdict(int)
    per_camera = defaultdict(list)
    with CSV_FILE.open() as f:
        for row in csv.DictReader(f):
            t = datetime.strptime(row["timestamp"], "%Y%m%dT%H%M%SZ")
            totals[t] += int(row["vehicles"])
            per_camera[row["camera"]].append((t, int(row["vehicles"]), int(row["score"])))
    return totals, per_camera


def draw():
    totals, per_camera = load()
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
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    print(f"saved {OUT} ({len(times)} capture times)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true",
                        help="redraw every 60s as history.csv grows")
    args = parser.parse_args()
    draw()
    while args.watch:
        time.sleep(60)
        draw()


if __name__ == "__main__":
    main()
