"""
Pull NSRDB (GOES Aggregated PSM v4) hourly weather for every bus for the given years.

    python data-scripts/nsrdb_pull.py --years 2024 2025 [--buses 101 102]
    python data-scripts/nsrdb_pull.py --years 2019 2020 --centers      # SW load centers instead of buses

Same request as solar_data.py but against the renamed host (developer.nlr.gov).
Writes data/load-data/inputs/bus{N}/NSRDB_weather-inputs_bus{N}_{year}.csv (or
inputs/center-{name}/NSRDB_weather-inputs_{name}_{year}.csv) in the existing hourly
format (UTC); existing files are skipped. Key from nrel-api-key.txt.
"""

import argparse
import pathlib
import time

import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
URL = "https://developer.nlr.gov/api/nsrdb/v2/solar/nsrdb-GOES-aggregated-v4-0-0-download.csv"
COLS = ["GHI", "DNI", "DHI", "Temperature", "Wind Speed", "Relative Humidity", "Surface Albedo"]
# EIA "SW" region load centers: Phoenix (APS, SRP), Tucson (TEP), Albuquerque (PNM), El Paso (EPE), Yuma (WALC area).
CENTERS = {"phoenix": (33.448, -112.074), "tucson": (32.222, -110.975), "albuquerque": (35.084, -106.651),
           "elpaso": (31.762, -106.485), "yuma": (32.692, -114.628)}


def pull(bus, lat, lng, year, key, out):
    payload = {"wkt": f"POINT({lng} {lat})", "names": str(year), "interval": 30, "utc": "true",
               "leap_day": "true", "attributes": "ghi,dni,dhi,air_temperature,wind_speed,relative_humidity,surface_albedo",
               "email": "charlesgulian@berkeley.edu", "full_name": "Charles Gulian", "affiliation": "UC Berkeley IEOR",
               "reason": "Research", "mailing_list": "false"}
    r = requests.post(URL, params={"api_key": key}, data=payload, timeout=180)   # key goes in the query string
    if r.status_code != 200:
        raise RuntimeError(f"bus {bus} {year}: HTTP {r.status_code}: {r.text[:300]}")
    tmp = out.with_suffix(".raw.csv")
    tmp.write_bytes(r.content)
    df = pd.read_csv(tmp, skiprows=2)
    df.columns = [c.strip() for c in df.columns]
    df["datetime"] = pd.to_datetime(df[["Year", "Month", "Day", "Hour", "Minute"]])
    df = df[["datetime"] + COLS].set_index("datetime").resample("h").asfreq()
    df.to_csv(out)
    tmp.unlink()
    return len(df), int(df.isna().sum().sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--years", type=int, nargs="+", required=True)
    p.add_argument("--buses", type=int, nargs="*", default=None)
    p.add_argument("--centers", action="store_true", help="pull the SW load centers instead of buses")
    p.add_argument("--sleep", type=float, default=2.0)
    a = p.parse_args()
    key = (ROOT / "nrel-api-key.txt").read_text().strip()
    if a.centers:
        points = [(name, lat, lng, f"center-{name}", name) for name, (lat, lng) in CENTERS.items()]
    else:
        bus = pd.read_csv(ROOT / "system-config" / "RTS-GMLC" / "bus.csv").set_index("Bus ID")
        points = [(b, bus.loc[b, "lat"], bus.loc[b, "lng"], f"bus{b}", f"bus{b}") for b in (a.buses or list(bus.index))]
    for b, lat, lng, folder, stem in points:
        for y in a.years:
            out = ROOT / "data" / "load-data" / "inputs" / folder / f"NSRDB_weather-inputs_{stem}_{y}.csv"
            if out.exists():
                print(f"bus {b} {y}: exists, skipped", flush=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            n, nan = pull(b, lat, lng, y, key, out)
            print(f"{stem} {y}: {n} hours, {nan} NaN", flush=True)
            time.sleep(a.sleep)


if __name__ == "__main__":
    main()
