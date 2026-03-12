import pandas as pd
import numpy as np

np.random.seed(42)

def generate_merchant_data(n=1000):
    industries = ["retail", "travel", "gaming", "saas", "hospitality", "digital_goods"]
    countries = ["IE", "UK", "NG", "DE", "FR", "ES"]

    df = pd.DataFrame({
        "merchant_id": [f"M{i:04d}" for i in range(n)],
        "industry": np.random.choice(industries, n),
        "country": np.random.choice(countries, n),
        "avg_transaction_value": np.random.uniform(10, 500, n),
        "monthly_volume": np.random.randint(50, 10000, n),
        "refund_rate": np.random.uniform(0, 0.2, n),
        "chargeback_rate": np.random.uniform(0, 0.1, n),
        "cross_border_ratio": np.random.uniform(0, 1, n),
    })

    high_risk_industries = df["industry"].isin(["gaming", "travel", "digital_goods"]).astype(int)

    risk_score_raw = (
        (df["refund_rate"] * 30) +
        (df["chargeback_rate"] * 50) +
        (df["cross_border_ratio"] * 15) +
        (high_risk_industries * 10)
    )

    df["risk_label"] = (risk_score_raw > 18).astype(int)
    return df

if __name__ == "__main__":
    df = generate_merchant_data()
    df.to_csv("data/merchant_data.csv", index=False)
    print("Generated data/merchant_data.csv")