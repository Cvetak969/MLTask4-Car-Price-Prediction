
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(file_path):
    """Učitavanje CSV skupa podataka."""
    return pd.read_csv(file_path)


def prepare_data(df):
    """Priprema karakteristika i ciljne promenljive."""

    df = df.copy()

    # Uklanjanje dupliranih redova
    df = df.drop_duplicates()

    # Kreiranje novih karakteristika
    df["car_age"] = 2026 - df["year"]

    df["mileage_per_year"] = (
        df["mileage(kilometers)"] /
        df["car_age"].replace(0, 1)
    )

    df["engine_volume_liters"] = df["volume(cm3)"] / 1000

    df["is_newer_car"] = (
        df["year"] >= 2015
    ).astype(int)

    df["is_high_mileage"] = (
        df["mileage(kilometers)"] > 300000
    ).astype(int)

    df["brand_model"] = (
        df["make"] + " " + df["model"]
    )

    X = df.drop(columns=["priceUSD"])
    y = df["priceUSD"]

    return X, y


def split_data(X, y):
    """Podela podataka na trening i test skup."""

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )
