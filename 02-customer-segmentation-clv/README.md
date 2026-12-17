# 🛍️ Customer Segmentation & Lifetime-Value Prediction (E-commerce)

Who are our best customers, who is slipping away, and **how much will each customer spend next quarter?**
An end-to-end customer-analytics project on 540k real transactions from a UK online retailer.

| | |
|---|---|
| **Data** | UCI Online Retail — 541,909 order lines, 4,334 customers, 37 countries, Dec-2010 → Dec-2011 |
| **Analyses** | Data cleaning · cohort retention · RFM segmentation (K-Means) · CLV regression |
| **Models** | Naive spend-rate baseline · Ridge (log) · LightGBM with Tweedie loss |
| **Validation** | Time-based split (features ≤ Aug-2011, target = Sep→Dec-2011 spend) + 5-fold CV |
| **Stack** | Python, pandas, scikit-learn, LightGBM, SciPy, matplotlib/seaborn |

## 1. Customer segments (RFM + K-Means)

![Segments](reports/figures/segments.png)

| Segment | Customers | Median recency | Median orders | Median spend | Share of revenue |
|---|---|---|---|---|---|
| **Champions** | 686 (16%) | 8 days | 10 | £3,715 | **64%** |
| **Loyal** | 1,182 (27%) | 52 days | 4 | £1,358 | 24% |
| **New & Low-Spend** | 820 (19%) | 17 days | 2 | £467 | 5% |
| **Lost / Hibernating** | 1,646 (38%) | 173 days | 1 | £297 | 7% |

**Actions:** protect Champions (account management, early access), nudge Loyal customers whose recency is rising,
convert New customers to a second order (onboarding flows), and run low-cost win-back for the Lost.
*k = 4 was chosen from the elbow/silhouette analysis (`reports/figures/choosing_k.png`) as the best trade-off between fit and actionable segments.*

## 2. Cohort retention

![Cohorts](reports/figures/cohort_retention.png)

Only **~19% of new 2011 customers buy again the following month**, while half of the original Dec-2010 cohort is still active after 11 months → second-purchase conversion is the biggest growth lever.

## 3. Predicting next-quarter spend (CLV)

Features are computed **only from data before 1 Sep 2011** (recency, tenure, order frequency and value, recent 30/90-day activity, product breadth, return rate, …); the target is net revenue over the following 100 days. 58.5% of customers bought again in that window, and spend is heavily right-skewed → LightGBM with a **Tweedie** objective.

| Model (5-fold CV) | MAE (£) | Spearman ρ | Top-10% revenue capture | AUC (buys again) |
|---|---|---|---|---|
| Naive: historical spend rate | 694 | 0.475 | 50.5% | 0.684 |
| Ridge regression (log) | 640 | **0.539** | 52.9% | **0.740** |
| **LightGBM (Tweedie)** | **610** | 0.528 | **54.4%** | 0.715 |

* The **top 10% of customers ranked by the model generate 54% of next-quarter revenue** (5.4× lift over random targeting).
* LightGBM gives the lowest error and best top-decile capture; the regularised linear model ranks "will they come back?" slightly better — an honest result showing that a simple, interpretable model is a strong baseline here.

![Lift](reports/figures/clv_lift_importance.png)

## Project structure

```
02-customer-segmentation-clv/
├── notebooks/01_eda_cohorts.ipynb   # cleaning decisions, seasonality, cohort retention
├── src/data.py                      # download + cleaning rules
├── src/segment.py                   # RFM table, k selection, K-Means, segment profiles
├── src/clv.py                       # time-split features/target, CV, lift & gains charts
├── reports/figures/                 # all charts
├── reports/*.json                   # segment profiles & CLV metrics
└── data/processed/                  # customer_segments.csv, clv_predictions.csv (generated)
```

## How to run

```bash
pip install -r requirements.txt
python -m src.segment   # ~5 s – writes segments + figures (downloads the data on first run)
python -m src.clv       # ~5 s – trains & evaluates CLV models
```

## Possible next steps
* Probabilistic BG/NBD + Gamma-Gamma model as a classic CLV benchmark.
* Product recommendations (market-basket analysis / association rules) per segment.
* Dashboard (Power BI / Streamlit) for marketing to browse segments and CLV scores.
