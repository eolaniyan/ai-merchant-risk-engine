import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


CATEGORICAL_COLUMNS = ["industry", "country"]
NUMERIC_COLUMNS = [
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


def train_model() -> None:
    df = pd.read_csv("data/merchant_data.csv")

    X = df[CATEGORICAL_COLUMNS + NUMERIC_COLUMNS]
    y = df["risk_label"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("num", "passthrough", NUMERIC_COLUMNS)
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=180,
            max_depth=14,
            min_samples_split=8,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("Model evaluation:\n")
    print(classification_report(y_test, preds))

    joblib.dump(model, "outputs/merchant_risk_model.pkl")
    print("Saved model to outputs/merchant_risk_model.pkl")


if __name__ == "__main__":
    train_model()