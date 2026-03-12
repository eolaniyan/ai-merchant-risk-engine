from data_simulator import generate_merchant_data
from risk_model import train_model
from scoring_engine import score_merchants


def main():
    df = generate_merchant_data(n_merchants=25000)
    df.to_csv("data/merchant_data.csv", index=False)
    print(f"Generated merchant dataset with {len(df):,} rows")

    train_model()
    score_merchants()

    print("\nMerchant Risk Engine pipeline complete.")


if __name__ == "__main__":
    main()