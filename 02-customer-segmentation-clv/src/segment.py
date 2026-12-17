"""RFM customer segmentation with K-Means.   Run:  python -m src.segment"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .data import ROOT, load_sales

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})


def rfm_table(sales: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    inv = sales.groupby(["CustomerID", "InvoiceNo"]).agg(date=("InvoiceDate", "max"),
                                                         value=("Revenue", "sum")).reset_index()
    rfm = inv.groupby("CustomerID").agg(
        Recency=("date", lambda d: (snapshot - d.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("value", "sum"))
    return rfm[rfm["Monetary"] > 0]


def name_segments(profile: pd.DataFrame) -> dict:
    """Give the 4 clusters business names from their median RFM profile."""
    champions = profile["Monetary"].idxmax()
    lost = profile["Recency"].idxmax()
    rest = profile.drop([champions, lost])
    new = rest["Frequency"].idxmin()
    loyal = rest.drop(new).index[0]
    return {champions: "Champions", loyal: "Loyal", new: "New & Low-Spend", lost: "Lost / Hibernating"}


def main():
    sales = load_sales()
    snapshot = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = rfm_table(sales, snapshot)
    X = StandardScaler().fit_transform(np.log1p(rfm[["Recency", "Frequency", "Monetary"]]))

    ks, inertia, sil = range(2, 9), [], []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_, sample_size=3000, random_state=SEED))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ks, inertia, "o-"); ax[0].set(title="Elbow method", xlabel="k", ylabel="Inertia")
    ax[1].plot(ks, sil, "o-", color="#c44536"); ax[1].set(title="Silhouette score", xlabel="k")
    fig.tight_layout(); fig.savefig(FIG / "choosing_k.png"); plt.close(fig)

    # k=4 balances silhouette with actionable, interpretable segments
    K = 4
    km = KMeans(K, n_init=20, random_state=SEED).fit(X)
    rfm["Cluster"] = km.labels_
    profile = rfm.groupby("Cluster").agg(Recency=("Recency", "median"), Frequency=("Frequency", "median"),
                                         Monetary=("Monetary", "median"), Customers=("Recency", "size"),
                                         Revenue=("Monetary", "sum"))
    mapping = name_segments(profile)
    rfm["Segment"] = rfm["Cluster"].map(mapping)
    profile.index = profile.index.map(mapping)
    profile["Customer share"] = profile["Customers"] / profile["Customers"].sum()
    profile["Revenue share"] = profile["Revenue"] / profile["Revenue"].sum()
    order = ["Champions", "Loyal", "New & Low-Spend", "Lost / Hibernating"]
    profile = profile.loc[order]
    print(profile.round(3))

    colors = {"Champions": "#2a6f97", "Loyal": "#61a5c2", "New & Low-Spend": "#f4a261", "Lost / Hibernating": "#c44536"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for seg in order:
        d = rfm[rfm["Segment"] == seg]
        ax[0].scatter(d["Recency"], d["Monetary"], s=6, alpha=0.5, label=seg, color=colors[seg])
    ax[0].set(yscale="log", xlabel="Recency (days since last purchase)", ylabel="Monetary (£, log scale)",
              title="Customer segments")
    ax[0].legend(markerscale=3, frameon=False)
    x = np.arange(len(order)); w = 0.38
    ax[1].bar(x - w/2, profile["Customer share"], w, label="Share of customers", color="#adb5bd")
    ax[1].bar(x + w/2, profile["Revenue share"], w, label="Share of revenue", color="#2a6f97")
    ax[1].set_xticks(x, order, rotation=10); ax[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax[1].set_title("Who brings the revenue?"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "segments.png"); plt.close(fig)

    out = ROOT / "data" / "processed"; out.mkdir(parents=True, exist_ok=True)
    rfm.to_csv(out / "customer_segments.csv")
    res = {"n_customers": int(len(rfm)), "k": K,
           "silhouette_by_k": dict(zip(map(int, ks), np.round(sil, 3).tolist())),
           "profile": profile.round(3).to_dict(orient="index")}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "segmentation.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
