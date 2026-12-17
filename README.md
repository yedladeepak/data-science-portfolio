# Data Science Portfolio — Deepak Reddy Yedla

Three end-to-end projects on real public data, each with an EDA notebook, reproducible `src/` pipeline, honest baselines, and business-focused results.

| # | Project | Problem type | Key result |
|---|---|---|---|
| 1 | [Customer Churn Prediction](01-customer-churn-prediction/) | Classification · explainability · decision-making | ROC-AUC 0.85; profit-optimised targeting **+54% campaign profit** vs. contacting everyone |
| 2 | [Customer Segmentation & CLV](02-customer-segmentation-clv/) | Clustering · cohort analysis · regression | 4 RFM segments (16% of customers = 64% of revenue); CLV model's top decile captures **54% of next-quarter revenue** |
| 3 | [Bike-Share Demand Forecasting](03-bike-demand-forecasting/) | Time-series forecasting · backtesting | Day-ahead station × hour forecasts; system error **19.2% → 13.8% WAPE** vs. seasonal naive |

**🌐 Portfolio site:** https://yedladeepak.github.io/data-science-portfolio/ · **▶ Live churn app:** https://deepak-churn-predictor.streamlit.app

**Tools:** Python, pandas, NumPy, scikit-learn, LightGBM, SHAP, SciPy, matplotlib, seaborn, Streamlit, Jupyter.

---

## Resume bullets (copy-paste)

**Customer Churn Prediction & Retention Optimisation** — *Python, scikit-learn, LightGBM, SHAP, Streamlit*
- Built a churn model on 7,043 telecom customers (tuned LightGBM, ROC-AUC 0.85, 5-fold CV) and explained drivers with SHAP (contract type, tenure, missing support services).
- Translated predictions into a profit-maximising contact threshold, increasing expected retention-campaign profit by 54% (\$43.9k → \$67.3k) while contacting half the customer base.
- Deployed an interactive Streamlit app that scores a customer's churn risk and recommends whether to send a retention offer.

**Customer Segmentation & Lifetime-Value Prediction** — *Python, pandas, scikit-learn, LightGBM*
- Cleaned 540k e-commerce transactions and built monthly cohort retention, revealing only ~19% of new customers re-purchase the next month.
- Segmented 4,334 customers with RFM + K-Means into 4 actionable groups; identified that 16% "Champions" generate 64% of revenue.
- Predicted next-quarter customer spend using leakage-free time-based features and a Tweedie LightGBM; the top 10% of predicted customers capture 54% of future revenue (5.4× lift).

**Day-Ahead Bike-Share Demand Forecasting** — *Python, pandas, LightGBM*
- Forecast hourly demand for 70 stations (588k station-hours) with a global Poisson LightGBM using leakage-safe lag, calendar and holiday features.
- Validated with a 3-month walk-forward backtest; reduced station-level MAE by 18% and system-wide WAPE from 19.2% to 13.8% versus a seasonal-naive baseline.

---

## Running the projects

Each folder is self-contained:

```bash
cd 01-customer-churn-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
```

Datasets are included in each `data/raw/` folder and are re-downloaded automatically if missing.
When publishing to GitHub, `data/raw/` and `models/` are excluded by `.gitignore` (the two retail/bike datasets are ~45 MB each).
