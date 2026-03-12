import pandas as pd
import numpy as np

np.random.seed(42)

INDUSTRIES = {
    "retail": 0.20,
    "travel": 0.70,
    "gaming": 0.90,
    "saas": 0.25,
    "hospitality": 0.45,
    "digital_goods": 0.80,
    "education": 0.15,
    "healthcare": 0.10
}

COUNTRIES = ["IE", "UK", "NG", "DE", "FR", "ES", "US", "CA", "NL", "AE"]


def generate_merchant_data(n_merchants: int = 25000) -> pd.DataFrame:
    industries = np.random.choice(list(INDUSTRIES.keys()), n_merchants)
    industry_risk = np.array([INDUSTRIES[i] for i in industries])

    merchant_age_months = np.random.randint(1, 121, n_merchants)
    avg_transaction_value = np.random.uniform(8, 1200, n_merchants)
    monthly_volume = np.random.randint(80, 50000, n_merchants)
    refund_rate = np.random.uniform(0.0, 0.20, n_merchants)
    chargeback_rate = np.random.uniform(0.0, 0.15, n_merchants)
    cross_border_ratio = np.random.uniform(0.0, 1.0, n_merchants)
    failed_authorization_rate = np.random.uniform(0.0, 0.35, n_merchants)
    device_diversity = np.random.randint(1, 1500, n_merchants)
    customer_country_diversity = np.random.randint(1, 80, n_merchants)
    weekend_transaction_ratio = np.random.uniform(0.05, 0.70, n_merchants)
    refund_latency_days = np.random.uniform(1, 45, n_merchants)
    settlement_delay_ratio = np.random.uniform(0.0, 0.20, n_merchants)

    # Normalize some directional risk features
    merchant_age_risk = np.clip(1 - (merchant_age_months / 120), 0, 1)
    volume_risk = np.clip(monthly_volume / 50000, 0, 1)
    ticket_risk = np.clip(avg_transaction_value / 1200, 0, 1)
    country_diversity_risk = np.clip(customer_country_diversity / 80, 0, 1)
    device_diversity_risk = np.clip(device_diversity / 1500, 0, 1)
    weekend_risk = np.clip((weekend_transaction_ratio - 0.30) / 0.40, 0, 1)
    refund_latency_risk = np.clip(refund_latency_days / 45, 0, 1)

    # Stronger and more realistic composite risk score
    risk_score_raw = (
        chargeback_rate * 0.24 +
        refund_rate * 0.16 +
        failed_authorization_rate * 0.14 +
        cross_border_ratio * 0.10 +
        industry_risk * 0.12 +
        merchant_age_risk * 0.08 +
        settlement_delay_ratio * 0.05 +
        weekend_risk * 0.03 +
        volume_risk * 0.03 +
        ticket_risk * 0.02 +
        country_diversity_risk * 0.02 +
        device_diversity_risk * 0.005 +
        refund_latency_risk * 0.005
    )

    # Add mild noise so results are less mechanically perfect
    risk_score_raw = risk_score_raw + np.random.normal(0, 0.02, n_merchants)
    risk_score_raw = np.clip(risk_score_raw, 0, 1)

    # Dynamic threshold: top 25% become positive/risky class
    threshold = np.quantile(risk_score_raw, 0.75)
    risk_label = (risk_score_raw >= threshold).astype(int)

    df = pd.DataFrame({
        "merchant_id": [f"M{i:06d}" for i in range(1, n_merchants + 1)],
        "industry": industries,
        "country": np.random.choice(COUNTRIES, n_merchants),
        "merchant_age_months": merchant_age_months,
        "industry_risk_score": industry_risk,
        "avg_transaction_value": avg_transaction_value.round(2),
        "monthly_volume": monthly_volume,
        "refund_rate": refund_rate.round(4),
        "chargeback_rate": chargeback_rate.round(4),
        "cross_border_ratio": cross_border_ratio.round(4),
        "failed_authorization_rate": failed_authorization_rate.round(4),
        "device_diversity": device_diversity,
        "customer_country_diversity": customer_country_diversity,
        "weekend_transaction_ratio": weekend_transaction_ratio.round(4),
        "refund_latency_days": refund_latency_days.round(2),
        "settlement_delay_ratio": settlement_delay_ratio.round(4),
        "risk_score_raw": risk_score_raw.round(4),
        "risk_label": risk_label
    })

    return df


if __name__ == "__main__":
    df = generate_merchant_data()
    df.to_csv("data/merchant_data.csv", index=False)
    print(f"Generated data/merchant_data.csv with {len(df):,} merchants")
    print(f"Positive class rate: {df['risk_label'].mean():.2%}")