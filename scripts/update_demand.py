"""Append newly published PJM hours to data/pjm_api_hourly.csv.

The hourly GitHub Action runs this. The Streamlit page only reads the file.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadline.ingest import load_api_key, refresh_hourly_file


def main():
    path = ROOT / "data" / "pjm_api_hourly.csv"
    print(refresh_hourly_file(path, load_api_key(ROOT)), flush=True)


if __name__ == "__main__":
    main()
