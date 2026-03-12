import pandas as pd
import joblib

def risk_band(score):
    if score < 0.35:
        return "Low"
    elif score < 0.70:
        return "Medium"
    return "High"

def recommendation(score):
    if score < 0.35:
        return "Approve with standard monitoring"
    elif score < 0.70:
        return "Approve with enhanced monitoring"
    return "Manual review required"

def score_merchants():
    model = joblib.load("outputs/merchant_risk_model.pkl")
    df = pd.read_csv("data/merchant_data.csv")

    X = df.drop(columns=["merchant_id", "risk_label"])
    probs = model.predict_proba(X)[:, 1]

    results = pd.DataFrame({
        "merchant_id": df["merchant_id"],
        "industry": df["industry"],
        "country": df["country"],
        "risk_score": probs.round(3)
    })

    results["risk_band"] = results["risk_score"].apply(risk_band)
    results["recommendation"] = results["risk_score"].apply(recommendation)

    results.to_csv("outputs/merchant_risk_scores.csv", index=False)
    print(results.head(10).to_string(index=False))
    print("\nSaved results to outputs/merchant_risk_scores.csv")

if __name__ == "__main__":
    score_merchants()