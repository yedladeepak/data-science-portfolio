"""Interactive churn-risk scorer.  Run:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.data import SERVICE_COLS  # noqa: E402

st.set_page_config(page_title="Churn Risk Scorer", page_icon="📉", layout="wide")
bundle_path = ROOT / "models" / "churn_model.joblib"


@st.cache_resource(show_spinner="Training the churn model (first launch only)...")
def get_bundle():
    if bundle_path.exists():
        try:
            return joblib.load(bundle_path)
        except Exception:
            pass  # e.g. saved with a different library version -> retrain below
    from src.model import build_bundle
    return build_bundle()


bundle = get_bundle()
model, threshold = bundle["model"], bundle["threshold"]

st.title("📉 Customer Churn Risk Scorer")
st.caption(f"Model: {bundle['model_name']} · profit-optimal contact threshold = {threshold:.2f}")

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("Account")
    tenure = st.slider("Tenure (months)", 0, 72, 5)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    monthly = st.slider("Monthly charges ($)", 18.0, 120.0, 80.0)
    paperless = st.radio("Paperless billing", ["Yes", "No"], horizontal=True)
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
with c2:
    st.subheader("Services")
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    phone = st.radio("Phone service", ["Yes", "No"], horizontal=True)
    addons = {}
    for col in ["MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]:
        addons[col] = st.checkbox(col, value=False)
with c3:
    st.subheader("Customer")
    gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
    senior = st.radio("Senior citizen", ["No", "Yes"], horizontal=True)
    partner = st.radio("Partner", ["No", "Yes"], horizontal=True)
    dependents = st.radio("Dependents", ["No", "Yes"], horizontal=True)


def addon_value(col, on):
    if col == "MultipleLines" and phone == "No":
        return "No phone service"
    if col != "MultipleLines" and internet == "No":
        return "No internet service"
    return "Yes" if on else "No"


row = {"gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
       "tenure": tenure, "PhoneService": phone, "InternetService": internet, "Contract": contract,
       "PaperlessBilling": paperless, "PaymentMethod": payment, "MonthlyCharges": monthly,
       "TotalCharges": monthly * tenure}
row.update({c: addon_value(c, v) for c, v in addons.items()})
X = pd.DataFrame([row])
X["AvgMonthlySpend"] = X["TotalCharges"] / X["tenure"].clip(lower=1)
X["NumServices"] = (X[SERVICE_COLS] == "Yes").sum(axis=1)
X["TenureBand"] = pd.cut(X["tenure"], [-1, 6, 12, 24, 48, 72],
                         labels=["0-6m", "6-12m", "1-2y", "2-4y", "4-6y"]).astype(str)

p = float(model.predict_proba(X[bundle["numeric"] + bundle["categorical"]])[0, 1])
st.divider()
m1, m2 = st.columns([1, 2])
m1.metric("Churn probability", f"{p:.0%}")
m1.progress(p)
if p >= threshold:
    m2.error("**Contact this customer** — expected value of a retention offer is positive.")
else:
    m2.success("**No action needed** — a retention offer would likely cost more than it saves.")
