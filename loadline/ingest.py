"""Pull PJM hourly demand from the EIA Open Data API."""

import os
from pathlib import Path

import pandas as pd
import requests

from loadline.prepare import project_root

URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
REGION = "PJM"


def load_api_key(root=None):
    key = os.environ.get("EIA_API_KEY", "").strip()
    if key:
        return key
    env_path = Path(root or project_root()) / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if line.startswith("EIA_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("Set EIA_API_KEY or add it to .env")


def pull_pjm_demand(api_key, page_size=5000, start=None, quiet=False):
    rows = []
    offset = 0
    total = None
    while total is None or offset < total:
        params = {
            "api_key": api_key,
            "frequency": "hourly",
            "data[0]": "value",
            "facets[respondent][]": REGION,
            "facets[type][]": "D",
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": page_size,
        }
        if start:
            params["start"] = start
        response = requests.get(URL, params=params, timeout=90)
        if response.status_code != 200:
            raise RuntimeError(f"EIA request failed ({response.status_code})")
        body = response.json()["response"]
        total = int(body["total"])
        batch = body["data"]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if not quiet:
            print(f"{offset:,} / {total:,}", flush=True)
    return pd.DataFrame(rows)


def _demand_changed(existing, fresh):
    if fresh.empty:
        return False
    old = existing.drop_duplicates("period", keep="last").set_index("period")["value"]
    new = fresh.drop_duplicates("period", keep="last").set_index("period")["value"]
    for period, value in new.items():
        if period not in old.index:
            return True
        try:
            if float(old.loc[period]) != float(value):
                return True
        except (TypeError, ValueError):
            return True
    return False


def refresh_hourly_file(path, api_key):
    """Append EIA hours that are newer than the saved file. Returns a short status."""
    path = Path(path)
    if not path.exists():
        frame = pull_pjm_demand(api_key, quiet=True)
        write_hourly_cache(path, frame)
        return f"Downloaded {len(frame):,} hours from EIA."

    existing = pd.read_csv(path)
    latest = str(existing["period"].max())
    fresh = pull_pjm_demand(api_key, start=latest, quiet=True)
    if not _demand_changed(existing, fresh):
        return "Checked EIA. The latest hour is already saved."

    combined = pd.concat([existing, fresh], ignore_index=True)
    combined = combined.drop_duplicates("period", keep="last").sort_values("period")
    added = int(combined["period"].nunique() - existing["period"].nunique())
    write_hourly_cache(path, combined)
    if added > 0:
        noun = "hour" if added == 1 else "hours"
        return f"Checked EIA and added {added} new {noun}."
    return "Checked EIA and updated the latest hour."


def write_hourly_cache(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
    return path
