import argparse
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
CAMERAS_FILE = ROOT / "cameras.json"
IMAGE_DIR = ROOT / "data" / "images"
DB_FILE = ROOT / "data" / "captures.db"


def load_cameras() -> list[dict]:
    return json.loads(CAMERAS_FILE.read_text())


def init_db() -> sqlite3.Connection:
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS captures (
               id INTEGER PRIMARY KEY,
               camera_id TEXT NOT NULL,
               captured_at TEXT NOT NULL,
               file_path TEXT NOT NULL,
               bytes INTEGER NOT NULL
           )"""
    )
    return conn


def capture_once(conn: sqlite3.Connection) -> int:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    ok = 0
    for cam in load_cameras():
        try:
            response = requests.get(cam["imageUrl"], timeout=10)
        except requests.RequestException as e:
            print(f"{cam['id']} failed: {e}")
            continue
        if response.status_code != 200:
            print(f"{cam['id']} status {response.status_code}")
            continue
        path = IMAGE_DIR / f"{cam['id']}_{stamp}.jpg"
        path.write_bytes(response.content)
        conn.execute(
            "INSERT INTO captures (camera_id, captured_at, file_path, bytes)"
            " VALUES (?, ?, ?, ?)",
            (cam["id"], now.isoformat(), str(path), len(response.content)),
        )
        ok += 1
    conn.commit()
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--once", action="store_true", help="single pass")
    group.add_argument("--loop", type=int, metavar="SECONDS",
                       help="repeat every N seconds")
    args = parser.parse_args()

    conn = init_db()
    if args.once:
        print(f"captured {capture_once(conn)} images")
    else:
        while True:
            print(f"captured {capture_once(conn)} images")
            time.sleep(args.loop)


if __name__ == "__main__":
    main()
