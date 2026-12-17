"""Lightweight training of the final churn model (used by the app on a fresh deployment).

Uses the hyper-parameters and profit-optimal threshold found by src/train.py,
so a server can rebuild the model in a few seconds without SHAP/plotting extras.
"""
import json

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import ROOT, TARGET, feature_columns, load_clean

DEFAULT_PARAMS = {"n_estimators": 600, "learning_rate": 0.01, "num_leaves": 7, "min_child_samples": 20,
                  "subsample": 0.7, "subsample_freq": 1, "colsample_bytree": 1.0, "reg_lambda": 1}


def build_bundle() -> dict:
    metrics_path = ROOT / "reports" / "metrics.json"
    params, threshold = DEFAULT_PARAMS, 0.17
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        params = {k.replace("clf__", ""): v for k, v in m.get("lightgbm_params", {}).items()} or params
        threshold = m.get("optimal_threshold", threshold)

    df = load_clean()
    numeric, categorical = feature_columns(df)
    prep = ColumnTransformer([
        ("num", "passthrough", numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), categorical),
    ], verbose_feature_names_out=False)
    model = Pipeline([("prep", prep), ("clf", LGBMClassifier(random_state=42, verbose=-1, **params))])
    model.fit(df[numeric + categorical], df[TARGET])
    return {"model": model, "threshold": float(threshold), "model_name": "LightGBM",
            "numeric": numeric, "categorical": categorical}
