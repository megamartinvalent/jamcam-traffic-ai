import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_cameras():
    cameras = json.loads((ROOT / "cameras.json").read_text())
    assert len(cameras) == 17
    assert len({c["id"] for c in cameras}) == 17
    assert all(c["imageUrl"].startswith("https://") for c in cameras)


def test_congestion_score_bounds():
    def score(total, density):
        return round(100 * (0.5 * min(total / 25, 1) + 0.5 * min(density / 0.35, 1)))
    assert score(0, 0) == 0
    assert score(25, 0.35) == 100
    assert score(100, 1) == 100
    assert 0 < score(10, 0.1) < 100


def test_history_schema_if_present():
    history = ROOT / "data" / "history.csv"
    if not history.exists():
        return
    with history.open() as f:
        header = next(csv.reader(f))
    assert header == ["timestamp", "camera", "vehicles", "cars", "buses",
                      "trucks", "motorcycles", "density", "score"]
