"""Feature engineering for a *day-ahead* forecast.

Every lag/rolling feature uses data at least 24 hours old, so the model could be
run at midnight to forecast all 24 hours of the next day for every station.
"""
import numpy as np
import pandas as pd

from .data import holidays

CALENDAR = ["hour_of_day", "dow", "is_weekend", "is_holiday", "month", "day_of_year_sin", "day_of_year_cos"]
LAGS = ["lag_24h", "lag_48h", "lag_168h", "lag_336h",
        "same_hour_mean_7d", "daily_total_lag_1d", "station_mean_28d", "station_hour_share_28d"]
STATIC = ["station_id", "lat", "long", "dockcount", "landmark_code"]
FEATURES = CALENDAR + LAGS + STATIC


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["station_id", "hour"]).copy()
    h = df["hour"]
    df["hour_of_day"] = h.dt.hour
    df["dow"] = h.dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    hol = holidays(h.min(), h.max())
    df["is_holiday"] = h.dt.date.isin(hol).astype(int)
    df["month"] = h.dt.month
    doy = h.dt.dayofyear
    df["day_of_year_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["day_of_year_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["landmark_code"] = df["landmark"].astype("category").cat.codes

    g = df.groupby("station_id")["pickups"]
    for lag in (24, 48, 168, 336):
        df[f"lag_{lag}h"] = g.shift(lag)
    # mean of the same hour over the previous 7 days (lags 24, 48, ..., 168)
    df["same_hour_mean_7d"] = sum(g.shift(24 * k) for k in range(1, 8)) / 7
    # yesterday's total at this station
    df["date"] = h.dt.normalize()
    daily = df.groupby(["station_id", "date"])["pickups"].sum().rename("daily_total_lag_1d").reset_index()
    daily["date"] += pd.Timedelta(days=1)
    df = df.merge(daily, on=["station_id", "date"], how="left")
    g = df.groupby("station_id")["pickups"]
    # station level & this hour's share of the station's traffic over the last 4 weeks (shifted 1 day)
    df["station_mean_28d"] = g.transform(lambda s: s.shift(24).rolling(24 * 28, min_periods=24 * 7).mean())
    hour_mean = df.groupby(["station_id", "hour_of_day"])["pickups"].transform(
        lambda s: s.shift(1).rolling(28, min_periods=7).mean())  # same hour, previous 28 days
    df["station_hour_share_28d"] = hour_mean / (df["station_mean_28d"] * 24 + 1e-6)
    return df
