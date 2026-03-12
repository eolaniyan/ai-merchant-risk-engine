import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

def train_model():
    df = pd.read_csv("data/merchant_data.csv")

    X = df.drop(columns=["merchant_id", "risk_label"])
    y = df["risk_label"]

    categorical = ["industry", "country"]
    numerical = ["avg_transaction_value", "monthly_volume", "refund_rate", "chargeback_rate", "cross_border_ratio"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", "passthrough", numerical)
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(classification_report(y_test, preds))

    joblib.dump(model, "outputs/merchant_risk_model.pkl")
    print("Saved model to outputs/merchant_risk_model.pkl")

if __name__ == "__main__":
    train_model()