"""Walk-forward backtest of day-ahead, station-level hourly demand forecasts.

Folds (expanding window): train on everything before the test month, test on
June, July and August 2015 in turn.     Run:  python -m src.train
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .data import ROOT, hourly_panel
from .features import FEATURES, add_features

warnings.filterwarnings("ignore")
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
TEST_MONTHS = ["2015-06", "2015-07", "2015-08"]
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"MAE": np.mean(np.abs(y - p)), "RMSE": np.sqrt(np.mean((y - p) ** 2)),
            "WAPE": np.abs(y - p).sum() / y.sum()}


def make_model():
    return LGBMRegressor(objective="poisson", n_estimators=800, learning_rate=0.03, num_leaves=63,
                         min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                         reg_lambda=1.0, random_state=SEED, verbose=-1, n_jobs=2)


def main():
    df = add_features(hourly_panel())
    df = df.dropna(subset=["lag_336h", "station_mean_28d"])  # need 2-4 weeks of history
    print(f"{len(df):,} station-hours, {df.station_id.nunique()} stations, "
          f"{df.hour.min():%Y-%m-%d} → {df.hour.max():%Y-%m-%d}")

    preds, rows = [], []
    for month in TEST_MONTHS:
        start = pd.Timestamp(month + "-01"); end = start + pd.offsets.MonthBegin(1)
        train, test = df[df.hour < start], df[(df.hour >= start) & (df.hour < end)].copy()
        model = make_model().fit(train[FEATURES], train["pickups"], categorical_feature=["station_id"])
        test["LightGBM"] = model.predict(test[FEATURES])
        test["Seasonal naive (same hour last week)"] = test["lag_168h"]
        test["Historical average (same hour, last 7 days)"] = test["same_hour_mean_7d"]
        for name in ["Seasonal naive (same hour last week)", "Historical average (same hour, last 7 days)", "LightGBM"]:
            station_level = metrics(test["pickups"], test[name])
            city = test.groupby("hour")[["pickups", name]].sum()
            city_level = metrics(city["pickups"], city[name])
            rows.append({"month": month, "model": name,
                         **{f"station_{k}": v for k, v in station_level.items()},
                         **{f"system_{k}": v for k, v in city_level.items()}})
        preds.append(test)
        print(f"  {month}: trained on {len(train):,} rows")

    res = pd.DataFrame(rows)
    summary = res.drop(columns="month").groupby("model", sort=False).mean()
    print(summary.round(3).to_string())
    allp = pd.concat(preds)

    # ---- Figures ---------------------------------------------------------
    city = allp.groupby("hour")[["pickups", "LightGBM", "Seasonal naive (same hour last week)"]].sum()
    wk = city.loc["2015-08-10":"2015-08-16"]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(wk.index, wk["pickups"], color="black", lw=1.6, label="Actual")
    ax.plot(wk.index, wk["LightGBM"], color="#2a6f97", lw=1.6, label="LightGBM (day-ahead)")
    ax.plot(wk.index, wk["Seasonal naive (same hour last week)"], color="#f4a261", lw=1, ls="--", label="Seasonal naive")
    ax.set(title="System-wide hourly pickups — test week 10–16 Aug 2015", ylabel="Bikes rented per hour")
    ax.legend(frameon=False, ncol=3); fig.tight_layout(); fig.savefig(FIG / "forecast_week.png"); plt.close(fig)

    top = allp.groupby("name")["pickups"].sum().nlargest(1).index[0]
    st = allp[(allp.name == top) & (allp.hour >= "2015-08-17") & (allp.hour < "2015-08-22")]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(st.hour, st.pickups, color="black", lw=1.4, label="Actual")
    ax.plot(st.hour, st.LightGBM, color="#2a6f97", lw=1.4, label="LightGBM")
    ax.set(title=f"Busiest station: {top} (Mon–Fri, 17–21 Aug 2015)", ylabel="Pickups per hour")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "forecast_station.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    s = summary["station_WAPE"]
    ax[0].barh([n.split(" (")[0] for n in s.index], s.values, color=["#f4a261", "#a9d6e5", "#2a6f97"])
    ax[0].set(title="Station-hour WAPE (lower is better)"); ax[0].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    final = make_model().fit(df[FEATURES], df["pickups"], categorical_feature=["station_id"])
    imp = pd.Series(final.booster_.feature_importance("gain"), index=FEATURES).sort_values().tail(10)
    ax[1].barh(imp.index, imp / imp.sum(), color="#2a6f97")
    ax[1].set(title="Top features (share of gain)"); ax[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    fig.tight_layout(); fig.savefig(FIG / "model_comparison.png"); plt.close(fig)

    out = {"test_months": TEST_MONTHS, "n_station_hours": int(len(df)), "n_stations": int(df.station_id.nunique()),
           "summary_mean_over_folds": summary.round(4).to_dict(orient="index"),
           "per_fold": res.round(4).to_dict(orient="records")}
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
