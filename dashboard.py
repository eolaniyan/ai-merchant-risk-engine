import streamlit as st
import pandas as pd
import joblib

st.title("AI Merchant Risk Engine")

model = joblib.load("outputs/merchant_risk_model.pkl")

industries = ["retail","travel","gaming","saas","hospitality","digital_goods"]
countries = ["IE","UK","NG","DE","FR","ES"]

industry = st.selectbox("Industry", industries)
country = st.selectbox("Country", countries)

avg_transaction = st.number_input("Average Transaction Value", value=100)
monthly_volume = st.number_input("Monthly Volume", value=1000)
refund_rate = st.slider("Refund Rate", 0.0, 0.2, 0.05)
chargeback_rate = st.slider("Chargeback Rate", 0.0, 0.1, 0.02)
cross_border_ratio = st.slider("Cross Border Ratio", 0.0, 1.0, 0.3)

if st.button("Score Merchant"):

    df = pd.DataFrame({
        "industry":[industry],
        "country":[country],
        "avg_transaction_value":[avg_transaction],
        "monthly_volume":[monthly_volume],
        "refund_rate":[refund_rate],
        "chargeback_rate":[chargeback_rate],
        "cross_border_ratio":[cross_border_ratio]
    })

    risk_score = model.predict_proba(df)[0][1]

    if risk_score < 0.35:
        tier = "LOW"
        action = "Approve with standard monitoring"
    elif risk_score < 0.7:
        tier = "MEDIUM"
        action = "Enhanced monitoring recommended"
    else:
        tier = "HIGH"
        action = "Manual review required"

    st.subheader("Risk Assessment")
    st.write(f"Risk Score: {risk_score:.2f}")
    st.write(f"Risk Tier: {tier}")
    st.write(f"Recommendation: {action}")