# 📉 Customer Churn Prediction with Profit-Optimised Retention

**▶ Live app: https://deepak-churn-predictor.streamlit.app**

Predict which telecom customers are about to leave, explain **why**, and decide **who is worth a retention offer** — turning a classifier into a business decision.

| | |
|---|---|
| **Data** | IBM Telco Customer Churn — 7,043 customers, 21 attributes, 26.5% churn |
| **Models** | Logistic Regression (baseline) vs. tuned LightGBM |
| **Explainability** | SHAP (global + per-feature effects) |
| **Decision layer** | Expected-profit curve → optimal contact threshold |
| **Deployment** | Streamlit risk-scoring app |
| **Stack** | Python, pandas, scikit-learn, LightGBM, SHAP, matplotlib/seaborn, Streamlit |

## Results (held-out test set, 1,409 customers)

| Model | CV ROC-AUC (5-fold) | Test ROC-AUC | Test PR-AUC | Brier |
|---|---|---|---|---|
| Logistic Regression | 0.847 ± 0.011 | 0.845 | 0.651 | 0.136 |
| **LightGBM (tuned)** | **0.850 ± 0.011** | **0.848** | **0.663** | **0.135** |

**Business impact.** With a retention offer costing \$50 that saves 35% of real churners for 12 months:

* Contacting **everyone** → expected profit **\$43.9k**
* Contacting only customers with churn probability ≥ **0.17** (706 of 1,409) → **\$67.3k**, catching **88% of churners**
* ➜ **+54% profit** versus a blanket campaign, while contacting half as many customers.

![Profit curve](reports/figures/profit_curve.png)

## What drives churn?

![SHAP summary](reports/figures/shap_summary.png)

* **Month-to-month contracts** churn at 43% vs. 3% for two-year contracts.
* Risk is highest in the **first 6 months** (53% churn) → retention should start at onboarding.
* **Fiber-optic** customers churn at 42% vs. 19% on DSL — a price/quality signal for the product team.
* No **online security / tech support** and **electronic-check** payment raise risk.

## Approach

1. **Cleaning** — `TotalCharges` blanks belong to brand-new customers (tenure 0) → set to 0, not dropped.
2. **Feature engineering** — tenure bands, number of subscribed services, average monthly spend.
3. **Modelling** — stratified 80/20 split; 5-fold CV; randomised hyper-parameter search for LightGBM. No class re-weighting, so probabilities stay **calibrated** (see `reports/figures/calibration.png`), which the profit calculation needs.
4. **Decision** — sweep thresholds 0→1 and compute expected campaign profit (`src/business.py`; assumptions are editable).
5. **Explain & serve** — SHAP for drivers; Streamlit app scores a single customer and recommends an action.

## Project structure

```
01-customer-churn-prediction/
├── app/streamlit_app.py      # interactive scorer
├── data/raw/                 # dataset (auto-downloaded if missing)
├── notebooks/01_eda.ipynb    # exploratory analysis with findings
├── reports/figures/          # ROC/PR, calibration, SHAP, profit curve
├── reports/metrics.json      # all metrics + chosen threshold
├── src/data.py               # loading, cleaning, feature engineering
├── src/business.py           # profit model for the retention campaign
└── src/train.py              # training, evaluation, explanation, model export
```

## How to run

```bash
pip install -r requirements.txt
python -m src.train                 # trains, evaluates, writes figures + models/churn_model.joblib (~20 s)
streamlit run app/streamlit_app.py  # opens the scoring app
```

## Possible next steps
* Uplift modelling (who *responds* to an offer, not just who churns) using A/B campaign data.
* Survival analysis to predict *when* a customer will churn.
* Monitor data drift and recalibrate monthly.
