
import os
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing import load_data, prepare_data, split_data


# Putanje do fajlova
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "cars.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_car_price_model.joblib")


# Učitavanje i priprema podataka
df = load_data(DATA_PATH)

X, y = prepare_data(df)

X_train, X_test, y_train, y_test = split_data(X, y)


# Učitavanje istreniranog modela
model = joblib.load(MODEL_PATH)


# Predviđanje cena
y_pred = model.predict(X_test)


# Izračunavanje evaluacionih metrika
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)


# Prikaz rezultata
print("=" * 50)
print("EVALUACIJA MODELA ZA PREDVIĐANJE CENA AUTOMOBILA")
print("=" * 50)

print(f"MAE:  {mae:.2f}")
print(f"MSE:  {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2:   {r2:.4f}")
