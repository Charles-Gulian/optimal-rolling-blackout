"""
Pull EIA-930 hourly demand for one region or balancing authority.

    python data-scripts/eia_demand.py [--respondent SW] [--start 2015-07-01] [--end 2025-12-31]

Reads the API key from api-key.txt at the repo root (gitignored). Writes
data/load-data/historical/EIA_hourly_demand_{respondent}_{start_year}_{end_year}.csv
with columns datetime_utc, demand_mw. The "hourly" frequency is UTC.
"""

import argparse
import pathlib
import time

import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
PAGE = 5000


def fetch(respondent, start, end, key):
    """All demand rows for the respondent between start and end, paginated."""
    rows, offset = [], 0
    while True:
        params = {"api_key": key, "frequency": "hourly", "data[0]": "value",
                  "facets[respondent][]": respondent, "facets[type][]": "D",
                  "start": f"{start}T00", "end": f"{end}T23",
                  "sort[0][column]": "period", "sort[0][direction]": "asc",
                  "offset": offset, "length": PAGE}
        r = requests.get(URL, params=params, timeout=60)
        r.raise_for_status()
        page = r.json()["response"]["data"]
        rows.extend(page)
        print(f"  {offset + len(page)} rows", flush=True)
        if len(page) < PAGE:
            return rows
        offset += PAGE
        time.sleep(0.2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--respondent", default="SW")
    p.add_argument("--start", default="2015-07-01")
    p.add_argument("--end", default="2025-12-31")
    a = p.parse_args()
    key = (ROOT / "api-key.txt").read_text().strip()
    rows = fetch(a.respondent, a.start, a.end, key)
    df = pd.DataFrame(rows)
    df["datetime_utc"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H")
    df["demand_mw"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[["datetime_utc", "demand_mw"]].drop_duplicates("datetime_utc").sort_values("datetime_utc")
    out = ROOT / "data" / "load-data" / "historical" / f"EIA_hourly_demand_{a.respondent}_{a.start[:4]}_{a.end[:4]}.csv"
    df.to_csv(out, index=False)
    full = pd.date_range(df.datetime_utc.min(), df.datetime_utc.max(), freq="h")
    print(f"{out}\n{len(df)} rows, {df.datetime_utc.min()} to {df.datetime_utc.max()}, "
          f"{len(full) - len(df)} missing hours, {df.demand_mw.isna().sum()} NaN, {(df.demand_mw <= 0).sum()} non-positive")


if __name__ == "__main__":
    main()
