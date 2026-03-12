from data_simulator import generate_merchant_data
from risk_model import train_model
from scoring_engine import score_merchants

if __name__ == "__main__":
    df = generate_merchant_data()
    df.to_csv("data/merchant_data.csv", index=False)
    train_model()
    score_merchants()