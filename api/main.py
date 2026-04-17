from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

model = joblib.load(MODEL_DIR / "xgb_sales_model.pkl")
feature_cols = joblib.load(MODEL_DIR / "feature_columns.pkl")


class SalesFeatures(BaseModel):
    store: int
    day_of_week: int
    month: int
    quarter: int
    week_of_year: int
    day_of_month: int
    is_weekend: int
    sales_lag_1: float
    sales_lag_7: float
    sales_lag_14: float
    sales_lag_28: float
    rolling_mean_7: float
    rolling_std_7: float
    rolling_mean_14: float
    rolling_std_14: float
    rolling_mean_28: float
    rolling_std_28: float


app = FastAPI(title="Retail Sales Forecasting API")


@app.get("/")
def home():
    return {"message": "Retail Sales Forecasting API is running"}


@app.post("/predict")
def predict(features: SalesFeatures):
    input_df = pd.DataFrame([features.model_dump()])[feature_cols]
    prediction = float(model.predict(input_df)[0])
    return {"predicted_sales": prediction}
