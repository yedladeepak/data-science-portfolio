"""Load and clean the UCI Online Retail dataset (UK online gift retailer, Dec-2010 → Dec-2011)."""
from pathlib import Path
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "online_retail.csv"
URL = ("https://raw.githubusercontent.com/databricks/Spark-The-Definitive-Guide/"
       "master/data/retail-data/all/online-retail-dataset.csv")
NON_PRODUCT = {"POST", "D", "M", "C2", "DOT", "BANK CHARGES", "AMAZONFEE", "CRUK", "PADS", "S", "B"}


def download() -> Path:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_PATH.exists():
        print(f"Downloading dataset (~45 MB) to {RAW_PATH} ...")
        urllib.request.urlretrieve(URL, RAW_PATH)
    return RAW_PATH


def load_transactions() -> pd.DataFrame:
    """Return all customer-linked product lines, including cancellations (flagged)."""
    df = pd.read_csv(download(), dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="%m/%d/%Y %H:%M")
    df = df.dropna(subset=["CustomerID"])                    # ~25% of lines are anonymous
    df["CustomerID"] = df["CustomerID"].str.replace(r"\.0$", "", regex=True)
    df = df[~df["StockCode"].str.upper().isin(NON_PRODUCT)]  # postage, fees, manual adjustments
    df = df[df["UnitPrice"] > 0].drop_duplicates()
    df["IsCancel"] = df["InvoiceNo"].str.startswith("C")
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    return df


def load_sales() -> pd.DataFrame:
    """Completed purchases only (no cancellations)."""
    df = load_transactions()
    return df[~df["IsCancel"] & (df["Quantity"] > 0)].copy()
