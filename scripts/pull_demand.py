"""Download PJM hourly demand into data/pjm_api_hourly.csv.

Run once with no arguments. `python scripts/pull_demand.py --hourly` repeats every hour.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadline.ingest import load_api_key, pull_pjm_demand, write_hourly_cache

INTERVAL_SECONDS = 60 * 60


def refresh_once():
    path = ROOT / "data" / "pjm_api_hourly.csv"
    frame = pull_pjm_demand(load_api_key(ROOT))
    if frame.empty:
        raise RuntimeError("EIA returned no demand rows")
    write_hourly_cache(path, frame)
    latest = frame["period"].iloc[-1]
    print(f"wrote {path} ({len(frame):,} rows), latest period {latest}", flush=True)


def main():
    hourly = "--hourly" in sys.argv
    while True:
        try:
            refresh_once()
        except Exception as exc:
            message = str(exc)
            if "api_key=" in message or "EIA_API_KEY" in message:
                message = "EIA request failed"
            print(f"refresh failed: {message}", flush=True)
            if not hourly:
                sys.exit(1)
        if not hourly:
            return
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
