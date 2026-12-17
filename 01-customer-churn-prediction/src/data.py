"""Load and clean the IBM Telco Customer Churn dataset."""
from pathlib import Path
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")

TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend",
           "NumServices"]
SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def download() -> Path:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_PATH.exists():
        print(f"Downloading dataset to {RAW_PATH} ...")
        urllib.request.urlretrieve(URL, RAW_PATH)
    return RAW_PATH


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(download())
    # TotalCharges is blank for brand-new customers (tenure == 0) -> 0 spend so far
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce").fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = (df[TARGET] == "Yes").astype(int)

    # Feature engineering
    df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["NumServices"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    df["TenureBand"] = pd.cut(df["tenure"], [-1, 6, 12, 24, 48, 72],
                              labels=["0-6m", "6-12m", "1-2y", "2-4y", "4-6y"]).astype(str)
    return df


def feature_columns(df: pd.DataFrame):
    categorical = [c for c in df.columns
                   if c not in NUMERIC + [TARGET, "customerID"]]
    return NUMERIC, categorical
