"""Bay Area Bike Share trips (Sep-2014 → Aug-2015) → hourly pickups per station."""
from pathlib import Path
import urllib.request

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = ("https://raw.githubusercontent.com/databricks/Spark-The-Definitive-Guide/"
        "master/data/bike-data/")
FILES = {"trips.csv": "201508_trip_data.csv", "stations.csv": "201508_station_data.csv"}


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for local, remote in FILES.items():
        if not (RAW / local).exists():
            print(f"Downloading {remote} ...")
            urllib.request.urlretrieve(BASE + remote, RAW / local)


def load_trips() -> pd.DataFrame:
    download()
    t = pd.read_csv(RAW / "trips.csv")
    t["start"] = pd.to_datetime(t["Start Date"], format="%m/%d/%Y %H:%M")
    return t.rename(columns={"Start Terminal": "station_id", "Subscriber Type": "user_type"})


def load_stations() -> pd.DataFrame:
    download()
    return pd.read_csv(RAW / "stations.csv")[["station_id", "name", "lat", "long", "dockcount", "landmark"]]


def hourly_panel() -> pd.DataFrame:
    """Complete station × hour grid (zeros where nobody rented a bike)."""
    trips = load_trips()
    trips["hour"] = trips["start"].dt.floor("h")
    counts = trips.groupby(["station_id", "hour"]).size().rename("pickups")
    hours = pd.date_range(trips["hour"].min().normalize(), trips["hour"].max().normalize()
                          + pd.Timedelta(hours=23), freq="h")
    stations = load_stations()
    idx = pd.MultiIndex.from_product([stations["station_id"], hours], names=["station_id", "hour"])
    panel = counts.reindex(idx, fill_value=0).reset_index()
    # Ignore hours before a station had its first trip (late installations / relocations)
    first = trips.groupby("station_id")["hour"].min().rename("first_seen")
    panel = panel.merge(first, on="station_id")
    panel = panel[panel["hour"] >= panel["first_seen"].dt.normalize()].drop(columns="first_seen")
    return panel.merge(stations, on="station_id")


def holidays(start, end):
    return set(USFederalHolidayCalendar().holidays(start, end).date)
