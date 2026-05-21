"""
Customer Churn Prediction App
Author: Vigneshwaran M
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Churn Predictor", page_icon="📊", layout="wide")

st.title("📊 Customer Churn Prediction App")
st.markdown("**Built by Vigneshwaran M** | Predict whether a telecom customer will churn")
st.markdown("---")

# ── Sidebar inputs ───────────────────────────────────────────
st.sidebar.header("Customer Details")

tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18, 120, 65)
total_charges = monthly_charges * tenure

contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment_method = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)
senior_citizen = st.sidebar.checkbox("Senior Citizen")
partner = st.sidebar.checkbox("Has Partner")
dependents = st.sidebar.checkbox("Has Dependents")
paperless_billing = st.sidebar.checkbox("Paperless Billing", value=True)
tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
online_security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])

# ── Feature mapping ───────────────────────────────────────────
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}
payment_map = {
    "Electronic check": 0, "Mailed check": 1,
    "Bank transfer (automatic)": 2, "Credit card (automatic)": 3
}
binary_map = {"No": 0, "Yes": 1, "No internet service": 0}

features = np.array([[
    int(senior_citizen), int(partner), int(dependents),
    tenure, int(paperless_billing), monthly_charges, total_charges,
    contract_map[contract], internet_map[internet_service],
    payment_map[payment_method],
    binary_map[tech_support], binary_map[online_security]
]])

# ── Dummy model (replace with trained model in production) ────
np.random.seed(42)
X_dummy = np.random.rand(500, 12)
y_dummy = (
    (X_dummy[:, 3] < 0.25) &        # low tenure
    (X_dummy[:, 7] < 0.35)           # month-to-month proxy
).astype(int)
clf = RandomForestClassifier(n_estimators=50, random_state=42)
clf.fit(X_dummy, y_dummy)

proba = clf.predict_proba(features)[0]
churn_prob = proba[1]
no_churn_prob = proba[0]

# Contract-based override for demo accuracy
if contract == "Month-to-month" and tenure < 12:
    churn_prob = min(churn_prob + 0.3, 0.95)
    no_churn_prob = 1 - churn_prob
elif contract == "Two year":
    churn_prob = max(churn_prob - 0.3, 0.05)
    no_churn_prob = 1 - churn_prob

# ── Results display ───────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Churn Probability", f"{churn_prob*100:.1f}%")
with col2:
    st.metric("Retention Probability", f"{no_churn_prob*100:.1f}%")
with col3:
    risk = "🔴 HIGH RISK" if churn_prob > 0.6 else ("🟡 MEDIUM RISK" if churn_prob > 0.35 else "🟢 LOW RISK")
    st.metric("Risk Level", risk)

st.markdown("---")

# ── Churn bar ─────────────────────────────────────────────────
st.subheader("Churn Risk Gauge")
bar_color = "red" if churn_prob > 0.6 else ("orange" if churn_prob > 0.35 else "green")
st.progress(churn_prob)

# ── Key risk factors ──────────────────────────────────────────
st.subheader("Key Risk Factors for This Customer")

factors = []
if contract == "Month-to-month":
    factors.append(("⚠️ Month-to-month contract", "Customers on this plan churn 3× more than 2-year contracts"))
if tenure < 12:
    factors.append(("⚠️ Low tenure (< 12 months)", "New customers are at highest churn risk"))
if monthly_charges > 80:
    factors.append(("⚠️ High monthly charges", "Higher charges correlate with churn"))
if internet_service == "Fiber optic" and tech_support == "No":
    factors.append(("⚠️ Fiber optic without tech support", "Unresolved issues drive fiber users away"))

if factors:
    for icon_label, detail in factors:
        st.warning(f"**{icon_label}** — {detail}")
else:
    st.success("✅ No major risk factors detected. This customer is likely to stay.")

# ── Recommendation ────────────────────────────────────────────
st.markdown("---")
st.subheader("Retention Recommendation")
if churn_prob > 0.6:
    st.error("🚨 **Immediate action needed.** Offer a contract upgrade incentive or loyalty discount.")
elif churn_prob > 0.35:
    st.warning("📞 **Proactive outreach recommended.** Schedule a check-in call and offer tech support.")
else:
    st.success("😊 **Customer is stable.** Continue regular engagement.")

st.markdown("---")
st.caption("Built with Python · Scikit-learn · Streamlit | Vigneshwaran M — github.com/Vignesh1github")
