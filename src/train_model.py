
import os
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neural_network import MLPRegressor

from preprocessing import load_data, prepare_data, split_data


# Putanje do fajlova
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "cars.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_car_price_model.joblib")


# Učitavanje i priprema podataka
df = load_data(DATA_PATH)
X, y = prepare_data(df)

X_train, X_test, y_train, y_test = split_data(X, y)


# Identifikacija numeričkih i kategorijskih karakteristika
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()


# Numerički transformator
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Kategorijski transformator
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])


# Objedinjavanje preprocesiranja
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# Konačni Pipeline model
final_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42
    ))
])


# Treniranje modela
final_model.fit(X_train, y_train)


# Čuvanje modela
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(final_model, MODEL_PATH)

print("Model je uspešno istreniran i sačuvan.")
print("Lokacija:", MODEL_PATH)
