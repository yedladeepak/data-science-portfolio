# 🚲 Day-Ahead Bike-Share Demand Forecasting (Station × Hour)

Forecast how many bikes will be rented at **each of 70 stations for every hour of tomorrow**, so an operator can plan overnight rebalancing and staff. One global LightGBM model, validated with a **walk-forward backtest** against standard forecasting baselines.

| | |
|---|---|
| **Data** | Bay Area Bike Share — 354,152 trips, 70 stations, Sep-2014 → Aug-2015 → 588k station-hours |
| **Task** | Day-ahead forecast (all features ≥ 24 h old) of hourly pickups per station |
| **Models** | Seasonal naive · 7-day same-hour average · global LightGBM (Poisson loss) |
| **Validation** | Expanding-window backtest on Jun, Jul and Aug 2015 (3 folds, no leakage) |
| **Stack** | Python, pandas, LightGBM, matplotlib/seaborn |

## Results (mean over the 3 backtest months)

| Model | Station-hour MAE | Station-hour RMSE | System-wide WAPE |
|---|---|---|---|
| Seasonal naive (same hour last week) | 0.499 | 1.188 | 19.2% |
| Historical average (same hour, last 7 days) | 0.524 | 1.213 | 42.1% |
| **LightGBM (global, Poisson)** | **0.409** | **0.876** | **13.8%** |

➜ **18% lower MAE and 26% lower RMSE** than the best baseline at station level, and system-wide error cut from **19.2% to 13.8%** WAPE.

![Forecast week](reports/figures/forecast_week.png)
![Busiest station](reports/figures/forecast_station.png)

## Approach

1. **Panel construction** — aggregate trips to a complete station × hour grid, filling hours with no rentals with 0 (77% of station-hours are zero).
2. **Features (all available at midnight the day before)**
   * calendar: hour, weekday, weekend, US federal holidays, month, smooth day-of-year terms
   * demand history: lags 24 h / 48 h / 168 h / 336 h, same-hour mean over the past 7 days, yesterday's total, 4-week station level and hourly profile
   * station: id (categorical), location, dock count, city
3. **Model** — a single *global* LightGBM across all stations with a **Poisson** objective (small, sparse counts).
4. **Backtest** — retrain before each test month and forecast it, mimicking production; metrics at station-hour and system level. WAPE is used instead of MAPE because of the many zeros.

![Model comparison](reports/figures/model_comparison.png)

**Insights (see `notebooks/01_eda.ipynb`)** — 88% of trips are subscribers with sharp 8 am / 5 pm commuter peaks; casual users ride mid-day and on weekends; 91% of trips are in San Francisco and the top 10 stations account for 45% of demand.

## Project structure

```
03-bike-demand-forecasting/
├── notebooks/01_eda.ipynb     # demand patterns: commuter peaks, cities, seasonality, sparsity
├── src/data.py                # download, station × hour panel
├── src/features.py            # leakage-safe day-ahead features
├── src/train.py               # walk-forward backtest, baselines, charts
└── reports/                   # metrics.json + figures
```

## How to run

```bash
pip install -r requirements.txt
python -m src.train     # ~2 min: downloads data on first run, runs 3-fold backtest, writes figures
```

## Possible next steps
* Add weather (temperature, rain) and event data — the largest remaining error source on unusual days.
* Forecast **net flow** (arrivals − departures) per station to directly drive rebalancing routes.
* Probabilistic forecasts (quantile LightGBM) to size bike buffers by risk level.
