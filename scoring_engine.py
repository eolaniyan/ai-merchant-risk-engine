import pandas as pd
import joblib


FEATURE_COLUMNS = [
    "industry",
    "country",
    "merchant_age_months",
    "industry_risk_score",
    "avg_transaction_value",
    "monthly_volume",
    "refund_rate",
    "chargeback_rate",
    "cross_border_ratio",
    "failed_authorization_rate",
    "device_diversity",
    "customer_country_diversity",
    "weekend_transaction_ratio",
    "refund_latency_days",
    "settlement_delay_ratio"
]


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


def top_reasons(row: pd.Series) -> str:
    reasons = []

    if row["chargeback_rate"] >= 0.04:
        reasons.append("High chargeback rate")
    if row["refund_rate"] >= 0.08:
        reasons.append("Elevated refund rate")
    if row["cross_border_ratio"] >= 0.65:
        reasons.append("High cross-border activity")
    if row["failed_authorization_rate"] >= 0.15:
        reasons.append("High failed authorization rate")
    if row["industry_risk_score"] >= 0.70:
        reasons.append("Higher-risk merchant category")
    if row["merchant_age_months"] <= 6:
        reasons.append("New merchant profile")

    return ", ".join(reasons[:3]) if reasons else "No major risk drivers detected"


def score_merchants() -> None:
    model = joblib.load("outputs/merchant_risk_model.pkl")
    df = pd.read_csv("data/merchant_data.csv")

    probs = model.predict_proba(df[FEATURE_COLUMNS])[:, 1]

    results = df.copy()
    results["predicted_risk_score"] = probs.round(4)
    results["risk_band"] = results["predicted_risk_score"].apply(risk_band)
    results["recommendation"] = results["predicted_risk_score"].apply(recommendation)
    results["top_reasons"] = results.apply(top_reasons, axis=1)

    results.to_csv("outputs/merchant_risk_scores.csv", index=False)

    summary = (
        results.groupby("risk_band")
        .agg(
            merchants=("merchant_id", "count"),
            avg_risk_score=("predicted_risk_score", "mean"),
            avg_chargeback_rate=("chargeback_rate", "mean"),
            avg_refund_rate=("refund_rate", "mean")
        )
        .reset_index()
    )
    summary.to_csv("outputs/risk_summary.csv", index=False)

    print("Saved outputs/merchant_risk_scores.csv")
    print("Saved outputs/risk_summary.csv")
    print("\nSample output:\n")
    print(results[
        ["merchant_id", "industry", "country", "predicted_risk_score", "risk_band", "recommendation", "top_reasons"]
    ].head(10).to_string(index=False))


if __name__ == "__main__":
    score_merchants()