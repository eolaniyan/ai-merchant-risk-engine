import os
import streamlit as st
import pandas as pd
import joblib

from data_simulator import generate_merchant_data
from risk_model import train_model
from scoring_engine import score_merchants


MODEL_PATH = "outputs/merchant_risk_model.pkl"
SCORED_DATA_PATH = "outputs/merchant_risk_scores.csv"
SUMMARY_PATH = "outputs/risk_summary.csv"

INDUSTRIES = ["retail", "travel", "gaming", "saas", "hospitality", "digital_goods", "education", "healthcare"]
COUNTRIES = ["IE", "UK", "NG", "DE", "FR", "ES", "US", "CA", "NL", "AE"]


def run_full_pipeline():
    df = generate_merchant_data(n_merchants=25000)
    df.to_csv("data/merchant_data.csv", index=False)
    train_model()
    score_merchants()


def risk_band(score: float) -> str:
    if score < 0.30:
        return "Low"
    if score < 0.60:
        return "Medium"
    return "High"


def recommendation(score: float) -> str:
    if score < 0.30:
        return "Approve with standard monitoring"
    if score < 0.60:
        return "Approve with enhanced monitoring"
    return "Manual review and tighter controls recommended"


st.set_page_config(page_title="AI Merchant Risk Engine", layout="wide")
st.title("AI Merchant Risk Engine")

st.markdown("""
### What this project does

This prototype simulates how a payment platform might use AI and analytics to assess **merchant risk**.

In plain English, the system looks at things like:

- refund rates  
- chargeback rates  
- cross-border activity  
- failed payment authorizations  
- industry risk  
- merchant age  

It then produces:

- a **risk score**
- a **risk tier** (Low / Medium / High)
- a simple **recommended action**
""")

with st.sidebar:
    st.header("System Controls")

    if st.button("Run / Refresh Full Pipeline"):
        with st.spinner("Generating data, training model, and scoring merchants..."):
            run_full_pipeline()
        st.success("Pipeline completed successfully.")

    st.markdown("---")
    st.write("Use the controls below to score a sample merchant manually.")

pipeline_ready = os.path.exists(MODEL_PATH) and os.path.exists(SCORED_DATA_PATH)

if not pipeline_ready:
    st.warning("No model or scored dataset found yet. Click **Run / Refresh Full Pipeline** in the sidebar.")
else:
    st.success("Model and scored merchant dataset loaded successfully.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Manual Merchant Assessment")

    industry = st.selectbox("Industry", INDUSTRIES)
    country = st.selectbox("Country", COUNTRIES)

    merchant_age_months = st.number_input("Merchant Age (months)", min_value=1, max_value=240, value=12)
    avg_transaction_value = st.number_input("Average Transaction Value", min_value=1.0, max_value=10000.0, value=120.0)
    monthly_volume = st.number_input("Monthly Transaction Volume", min_value=1, max_value=500000, value=5000)

    refund_rate = st.slider("Refund Rate", 0.0, 0.30, 0.05)
    chargeback_rate = st.slider("Chargeback Rate", 0.0, 0.15, 0.02)
    cross_border_ratio = st.slider("Cross-Border Ratio", 0.0, 1.0, 0.30)
    failed_authorization_rate = st.slider("Failed Authorization Rate", 0.0, 0.50, 0.06)

    device_diversity = st.number_input("Device Diversity", min_value=1, max_value=5000, value=120)
    customer_country_diversity = st.number_input("Customer Country Diversity", min_value=1, max_value=200, value=8)
    weekend_transaction_ratio = st.slider("Weekend Transaction Ratio", 0.0, 1.0, 0.22)
    refund_latency_days = st.number_input("Average Refund Latency (days)", min_value=0.0, max_value=90.0, value=7.0)
    settlement_delay_ratio = st.slider("Settlement Delay Ratio", 0.0, 0.50, 0.03)

    industry_risk_map = {
        "retail": 0.20,
        "travel": 0.70,
        "gaming": 0.85,
        "saas": 0.25,
        "hospitality": 0.40,
        "digital_goods": 0.75,
        "education": 0.15,
        "healthcare": 0.10
    }

    if st.button("Score This Merchant"):
        if not os.path.exists(MODEL_PATH):
            st.error("Model not found. Run the full pipeline first.")
        else:
            model = joblib.load(MODEL_PATH)
            input_df = pd.DataFrame({
                "industry": [industry],
                "country": [country],
                "merchant_age_months": [merchant_age_months],
                "industry_risk_score": [industry_risk_map[industry]],
                "avg_transaction_value": [avg_transaction_value],
                "monthly_volume": [monthly_volume],
                "refund_rate": [refund_rate],
                "chargeback_rate": [chargeback_rate],
                "cross_border_ratio": [cross_border_ratio],
                "failed_authorization_rate": [failed_authorization_rate],
                "device_diversity": [device_diversity],
                "customer_country_diversity": [customer_country_diversity],
                "weekend_transaction_ratio": [weekend_transaction_ratio],
                "refund_latency_days": [refund_latency_days],
                "settlement_delay_ratio": [settlement_delay_ratio]
            })

            score = float(model.predict_proba(input_df)[0][1])
            st.metric("Predicted Risk Score", f"{score:.2f}")
            st.write(f"**Risk Tier:** {risk_band(score)}")
            st.write(f"**Recommended Action:** {recommendation(score)}")

with col2:
    st.subheader("Dataset Overview")

    if pipeline_ready:
        scored_df = pd.read_csv(SCORED_DATA_PATH)
        summary_df = pd.read_csv(SUMMARY_PATH)

        c1, c2, c3 = st.columns(3)
        c1.metric("Merchants Analysed", f"{len(scored_df):,}")
        c2.metric("High Risk Merchants", f"{(scored_df['risk_band'] == 'High').sum():,}")
        c3.metric("Avg Predicted Risk", f"{scored_df['predicted_risk_score'].mean():.2f}")

        st.markdown("#### Risk Tier Breakdown")
        risk_counts = scored_df["risk_band"].value_counts().sort_index()
        st.bar_chart(risk_counts)

        st.markdown("#### Average Risk by Industry")
        avg_risk_by_industry = scored_df.groupby("industry")["predicted_risk_score"].mean().sort_values(ascending=False)
        st.bar_chart(avg_risk_by_industry)

        st.markdown("#### Average Risk by Country")
        avg_risk_by_country = scored_df.groupby("country")["predicted_risk_score"].mean().sort_values(ascending=False)
        st.bar_chart(avg_risk_by_country)

        st.markdown("#### Top 20 Highest Risk Merchants")
        top20 = scored_df.sort_values("predicted_risk_score", ascending=False)[
            ["merchant_id", "industry", "country", "predicted_risk_score", "risk_band", "top_reasons"]
        ].head(20)
        st.dataframe(top20, use_container_width=True)

        with st.expander("Plain-English explanation of the charts"):
            st.write("""
            - **Risk Tier Breakdown** shows how many merchants fall into Low, Medium, and High risk buckets.
            - **Average Risk by Industry** helps explain which merchant categories the model considers more sensitive.
            - **Average Risk by Country** shows where the simulated dataset has higher concentrations of risky behavior.
            - **Top 20 Highest Risk Merchants** gives example merchants that would likely be reviewed manually.
            """)

        with st.expander("Model summary table"):
            st.dataframe(summary_df, use_container_width=True)