"""Train, compare and evaluate churn models; pick a profit-maximising threshold.

Run from the project root:  python -m src.train
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import ROOT, TARGET, feature_columns, load_clean
from .business import BusinessCase, profit_curve

warnings.filterwarnings("ignore")
SEED = 42
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})


def make_preprocessor(numeric, categorical, scale=True):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary",
                              sparse_output=False), categorical),
    ], verbose_feature_names_out=False)


def main():
    df = load_clean()
    numeric, categorical = feature_columns(df)
    X, y = df[numeric + categorical], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # 1) Baseline: regularised logistic regression
    logreg = Pipeline([("prep", make_preprocessor(numeric, categorical)),
                       ("clf", LogisticRegression(C=0.5, max_iter=2000))])

    # 2) Gradient boosting with a small randomised hyper-parameter search
    lgbm_base = Pipeline([("prep", make_preprocessor(numeric, categorical, scale=False)),
                          ("clf", LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1))])
    # No class re-weighting: we want calibrated probabilities for the profit decision.
    search = RandomizedSearchCV(
        lgbm_base,
        {"clf__n_estimators": [200, 400, 600],
         "clf__learning_rate": [0.01, 0.02, 0.05],
         "clf__num_leaves": [7, 15, 31],
         "clf__min_child_samples": [20, 50, 100],
         "clf__subsample": [0.7, 0.9, 1.0], "clf__subsample_freq": [1],
         "clf__colsample_bytree": [0.6, 0.8, 1.0],
         "clf__reg_lambda": [0, 1, 5]},
        n_iter=20, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=2)
    search.fit(X_tr, y_tr)
    lgbm = search.best_estimator_
    print("Best LightGBM params:", search.best_params_)

    # Cross-validated comparison on the training set
    rows = {}
    for name, model in {"Logistic Regression": logreg, "LightGBM": lgbm}.items():
        s = cross_validate(model, X_tr, y_tr, cv=cv, scoring=["roc_auc", "average_precision"])
        rows[name] = {"cv_roc_auc": s["test_roc_auc"].mean(), "cv_roc_auc_std": s["test_roc_auc"].std(),
                      "cv_pr_auc": s["test_average_precision"].mean()}
    print(pd.DataFrame(rows).T.round(4))

    # Hold-out evaluation
    results, probas = {}, {}
    for name, model in {"Logistic Regression": logreg, "LightGBM": lgbm}.items():
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_te)[:, 1]
        probas[name] = p
        pred = (p >= 0.5).astype(int)
        results[name] = {**rows[name],
                         "test_roc_auc": roc_auc_score(y_te, p),
                         "test_pr_auc": average_precision_score(y_te, p),
                         "test_brier": brier_score_loss(y_te, p),
                         "test_precision@0.5": precision_score(y_te, pred),
                         "test_recall@0.5": recall_score(y_te, pred),
                         "test_f1@0.5": f1_score(y_te, pred)}
    res = pd.DataFrame(results).T
    print(res.round(4))

    best_name = res["test_roc_auc"].idxmax()
    best = {"Logistic Regression": logreg, "LightGBM": lgbm}[best_name]
    p_best = probas[best_name]

    # Business: choose the threshold that maximises expected retention profit
    case = BusinessCase()
    curve = profit_curve(y_te.values, p_best, X_te["MonthlyCharges"].values, case)
    opt = curve.loc[curve["profit"].idxmax()]
    everyone = curve.iloc[0]["profit"]  # threshold 0 -> contact everyone
    print(f"\nBest model: {best_name}. Optimal threshold {opt.threshold:.2f} -> "
          f"profit ${opt.profit:,.0f} on {len(y_te)} test customers "
          f"(contact {int(opt.n_targeted)} customers, catch {opt.recall:.0%} of churners)")

    # ---- Figures ----------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        ax[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_te, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_te, p)
        ax[1].plot(rc, pr, label=f"{name} (AP {average_precision_score(y_te, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax[0].set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(y_te.mean(), ls="--", color="grey", lw=1, label=f"Base rate {y_te.mean():.2f}")
    ax[1].set(title="Precision-Recall curve (test set)", xlabel="Recall", ylabel="Precision")
    for a in ax: a.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "roc_pr_curves.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for name, p in probas.items():
        frac, mean = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, "o-", label=name)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(title="Calibration (test set)", xlabel="Predicted churn probability", ylabel="Observed churn rate")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "calibration.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(curve.threshold, curve.profit / 1000, color="#2a6f97", lw=2)
    ax.axvline(opt.threshold, ls="--", color="#c44536")
    ax.annotate(f"optimum t={opt.threshold:.2f}\n${opt.profit/1000:,.1f}k",
                (opt.threshold, opt.profit / 1000), xytext=(10, -40), textcoords="offset points")
    ax.axhline(0, color="grey", lw=1)
    ax.set(title="Expected retention-campaign profit vs. decision threshold",
           xlabel="Contact customers with churn probability ≥ threshold", ylabel="Profit on test set ($k)")
    fig.tight_layout(); fig.savefig(FIG / "profit_curve.png"); plt.close(fig)

    # SHAP explanations for the tree model
    prep, clf = lgbm.named_steps["prep"], lgbm.named_steps["clf"]
    Xt = pd.DataFrame(prep.transform(X_te), columns=prep.get_feature_names_out())
    sv = shap.TreeExplainer(clf).shap_values(Xt)
    sv = sv[1] if isinstance(sv, list) else sv
    plt.figure()
    shap.summary_plot(sv, Xt, max_display=15, show=False, plot_size=(8, 6))
    plt.title("What drives churn? (SHAP, LightGBM)"); plt.tight_layout()
    plt.savefig(FIG / "shap_summary.png", bbox_inches="tight"); plt.close()
    importance = (pd.Series(np.abs(sv).mean(0), index=Xt.columns)
                  .sort_values(ascending=False).head(10))

    # Persist
    joblib.dump({"model": best, "threshold": float(opt.threshold), "model_name": best_name,
                 "numeric": numeric, "categorical": categorical}, ROOT / "models" / "churn_model.joblib")
    metrics = {"best_model": best_name, "lightgbm_params": search.best_params_,
               "models": res.round(4).to_dict(orient="index"),
               "business_case": case.__dict__,
               "optimal_threshold": round(float(opt.threshold), 2),
               "profit_at_optimum": round(float(opt.profit), 0),
               "profit_contact_everyone": round(float(everyone), 0),
               "customers_contacted": int(opt.n_targeted), "churners_caught_pct": round(float(opt.recall), 3),
               "test_size": int(len(y_te)),
               "top_shap_features": importance.round(4).to_dict()}
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print("Saved model, metrics and figures.")


if __name__ == "__main__":
    main()
