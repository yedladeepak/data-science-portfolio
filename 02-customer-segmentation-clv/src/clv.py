"""Predict each customer's spend over the next ~3 months (CLV) from their history.

Time-based split (no leakage):
  * calibration window  2010-12-01 → 2011-08-31  -> features
  * holdout window      2011-09-01 → 2011-12-09  -> target = revenue in that window

Run:  python -m src.clv
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold

from .data import ROOT, load_transactions

warnings.filterwarnings("ignore")
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
CUTOFF = pd.Timestamp("2011-09-01")
END = pd.Timestamp("2011-12-10")
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})


def build_features(tx: pd.DataFrame) -> pd.DataFrame:
    cal = tx[tx["InvoiceDate"] < CUTOFF]
    sales = cal[~cal["IsCancel"] & (cal["Quantity"] > 0)]
    inv = (sales.groupby(["CustomerID", "InvoiceNo"])
           .agg(date=("InvoiceDate", "max"), value=("Revenue", "sum"), items=("Quantity", "sum"))
           .reset_index().sort_values("date"))
    inv["gap"] = inv.groupby("CustomerID")["date"].diff().dt.days

    g = inv.groupby("CustomerID")
    f = pd.DataFrame({
        "recency_days": (CUTOFF - g["date"].max()).dt.days,
        "tenure_days": (CUTOFF - g["date"].min()).dt.days,
        "n_orders": g["InvoiceNo"].nunique(),
        "revenue_total": g["value"].sum(),
        "avg_order_value": g["value"].mean(),
        "max_order_value": g["value"].max(),
        "avg_items_per_order": g["items"].mean(),
        "avg_days_between_orders": g["gap"].mean(),
        "std_days_between_orders": g["gap"].std(),
    })
    for days in (30, 90):
        recent = inv[inv["date"] >= CUTOFF - pd.Timedelta(days=days)].groupby("CustomerID")
        f[f"revenue_last_{days}d"] = recent["value"].sum()
        f[f"orders_last_{days}d"] = recent["InvoiceNo"].nunique()
    f["n_unique_products"] = sales.groupby("CustomerID")["StockCode"].nunique()
    f["n_active_months"] = sales.groupby("CustomerID")["InvoiceDate"].apply(lambda d: d.dt.to_period("M").nunique())
    cancels = cal[cal["IsCancel"]].groupby("CustomerID")["Revenue"].sum().abs()
    f["return_rate"] = (cancels / f["revenue_total"]).reindex(f.index).fillna(0).clip(0, 1)
    f["is_uk"] = (sales.groupby("CustomerID")["Country"].first() == "United Kingdom").astype(int)
    f["spend_rate_per_day"] = f["revenue_total"] / f["tenure_days"].clip(lower=30)
    return f.fillna({c: 0 for c in f.columns if c.startswith(("revenue_last", "orders_last"))}).fillna(-1)


def build_target(tx: pd.DataFrame, customers) -> pd.Series:
    hold = tx[(tx["InvoiceDate"] >= CUTOFF) & (tx["InvoiceDate"] < END)]
    net = hold.groupby("CustomerID")["Revenue"].sum()  # net of returns
    return net.reindex(customers).fillna(0).clip(lower=0).rename("future_revenue")


def make_gbm():
    return LGBMRegressor(objective="tweedie", tweedie_variance_power=1.3, n_estimators=600,
                         learning_rate=0.02, num_leaves=15, min_child_samples=30, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=2)


def top_decile_capture(y_true, y_pred, q=0.10):
    n = max(1, int(len(y_true) * q))
    idx = np.argsort(-y_pred)[:n]
    return y_true[idx].sum() / y_true.sum()


def evaluate(name, y, p, bought):
    return {"model": name,
            "MAE (£)": mean_absolute_error(y, p),
            "RMSE (£)": mean_squared_error(y, p) ** 0.5,
            "Spearman": spearmanr(y, p).correlation,
            "Top-10% revenue capture": top_decile_capture(y, p),
            "AUC (will buy again)": roc_auc_score(bought, p)}


def main():
    tx = load_transactions()
    X = build_features(tx)
    y = build_target(tx, X.index)
    print(f"{len(X)} customers, {(y > 0).mean():.1%} bought again in holdout window")

    # 5-fold cross-validation with out-of-fold predictions for every customer
    horizon = (END - CUTOFF).days
    oof = {k: np.zeros(len(X)) for k in ["Naive: historical spend rate", "Ridge regression (log)", "LightGBM (Tweedie)"]}
    fold_rows = []
    for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X)):
        X_tr, X_te, y_tr = X.iloc[tr], X.iloc[te], y.iloc[tr]
        y_tr_c = y_tr.clip(upper=y_tr.quantile(0.995))  # tame a handful of wholesale-sized outliers
        # Baseline 1: "they'll keep spending at their historical daily rate"
        oof["Naive: historical spend rate"][te] = X_te["spend_rate_per_day"] * horizon
        # Baseline 2: linear model on log-features
        lin = Ridge(alpha=1.0).fit(np.log1p(X_tr.clip(lower=0)), np.log1p(y_tr_c))
        oof["Ridge regression (log)"][te] = np.expm1(lin.predict(np.log1p(X_te.clip(lower=0)))).clip(min=0)
        # Main model: LightGBM with Tweedie loss (many zeros + long right tail)
        gbm = make_gbm().fit(X_tr, y_tr_c)
        oof["LightGBM (Tweedie)"][te] = gbm.predict(X_te)
        yt = y.iloc[te].values
        for name, p in oof.items():
            fold_rows.append(evaluate(name, yt, p[te], (yt > 0).astype(int)) | {"fold": fold})
    folds = pd.DataFrame(fold_rows)
    res = folds.drop(columns="fold").groupby("model").mean()
    res_std = folds.drop(columns="fold").groupby("model").std()
    res = res.loc[list(oof)]
    print(res.round(3).to_string())
    y_all = y.values
    p_gbm, p_lin, p_naive = oof["LightGBM (Tweedie)"], oof["Ridge regression (log)"], oof["Naive: historical spend rate"]
    gbm = make_gbm().fit(X, y.clip(upper=y.quantile(0.995)))  # final model on all customers

    # Lift chart: actual future revenue by predicted decile
    dec = pd.DataFrame({"y": y_all, "p": p_gbm})
    dec["decile"] = pd.qcut(dec["p"].rank(method="first"), 10, labels=range(10, 0, -1))
    lift = dec.groupby("decile", observed=True).agg(actual=("y", "mean"), predicted=("p", "mean")).sort_index(ascending=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    x = np.arange(1, 11)
    ax[0].bar(x - 0.2, lift["actual"].values, 0.4, label="Actual", color="#2a6f97")
    ax[0].bar(x + 0.2, lift["predicted"].values, 0.4, label="Predicted", color="#a9d6e5")
    ax[0].set(xticks=x, xlabel="Predicted CLV decile (1 = highest)", ylabel="Avg revenue next 3 months (£)",
              title="Lift chart — LightGBM (out-of-fold)")
    ax[0].legend(frameon=False)
    imp = pd.Series(gbm.booster_.feature_importance("gain"), index=X.columns).sort_values().tail(10)
    ax[1].barh(imp.index, imp / imp.sum(), color="#2a6f97")
    ax[1].set(title="Top features (share of gain)"); ax[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    fig.tight_layout(); fig.savefig(FIG / "clv_lift_importance.png"); plt.close(fig)

    # Cumulative revenue capture (gains curve)
    fig, ax = plt.subplots(figsize=(6, 4.3))
    for name, p in [("LightGBM", p_gbm), ("Ridge", p_lin), ("Naive", p_naive)]:
        order = np.argsort(-p)
        ax.plot(np.linspace(0, 1, len(order)), np.cumsum(y_all[order]) / y_all.sum(), label=name)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Random")
    ax.set(xlabel="Share of customers targeted (ranked by prediction)", ylabel="Share of future revenue captured",
           title="Gains curve")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "clv_gains_curve.png"); plt.close(fig)

    out = {"calibration_end": str(CUTOFF.date()), "holdout_days": horizon,
           "n_customers": int(len(X)), "repeat_rate_holdout": round(float((y > 0).mean()), 3),
           "cv_mean": res.round(4).to_dict(orient="index"),
           "cv_std": res_std.round(4).to_dict(orient="index")}
    (ROOT / "reports" / "clv_metrics.json").write_text(json.dumps(out, indent=2))
    pred = pd.Series(gbm.predict(X), index=X.index, name="predicted_clv_3m")
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    pred.to_csv(ROOT / "data" / "processed" / "clv_predictions.csv")


if __name__ == "__main__":
    main()
