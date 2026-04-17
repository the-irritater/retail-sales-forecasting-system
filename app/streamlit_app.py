from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

model = joblib.load(MODEL_DIR / "xgb_sales_model.pkl")
feature_cols = joblib.load(MODEL_DIR / "feature_columns.pkl")
store_daily = joblib.load(MODEL_DIR / "store_daily_history.pkl")


def recursive_forecast_for_store(history_df: pd.DataFrame, store_id: int, fitted_model, horizon: int = 14) -> pd.DataFrame:
    current = (
        history_df[history_df["store"] == store_id]
        .copy()
        .sort_values("date")
        .reset_index(drop=True)
    )

    forecasts = []

    for _ in range(horizon):
        next_date = current["date"].max() + pd.Timedelta(days=1)
        row = {
            "date": next_date,
            "store": store_id,
            "day_of_week": next_date.dayofweek,
            "month": next_date.month,
            "quarter": ((next_date.month - 1) // 3) + 1,
            "week_of_year": int(next_date.isocalendar().week),
            "day_of_month": next_date.day,
            "is_weekend": int(next_date.dayofweek in [5, 6]),
        }

        sales_hist = current["sales"]
        for lag in [1, 7, 14, 28]:
            row[f"sales_lag_{lag}"] = float(sales_hist.iloc[-lag])

        for window in [7, 14, 28]:
            row[f"rolling_mean_{window}"] = float(sales_hist.iloc[-window:].mean())
            row[f"rolling_std_{window}"] = float(sales_hist.iloc[-window:].std())

        X_future = pd.DataFrame([row])[feature_cols]
        pred = float(fitted_model.predict(X_future)[0])

        forecasts.append({"date": next_date, "store": store_id, "predicted_sales": pred})
        current = pd.concat(
            [current, pd.DataFrame([{"date": next_date, "store": store_id, "sales": pred}])],
            ignore_index=True,
        )

    return pd.DataFrame(forecasts)


st.title("Retail Sales Forecasting Dashboard")

store_id = st.selectbox("Select store", sorted(store_daily["store"].unique()))
horizon = st.slider("Forecast horizon (days)", min_value=7, max_value=30, value=14)

hist = store_daily[store_daily["store"] == store_id].copy().sort_values("date")
forecast_df = recursive_forecast_for_store(store_daily, store_id=store_id, fitted_model=model, horizon=horizon)

st.subheader("Historical sales")
st.line_chart(hist.set_index("date")["sales"])

st.subheader("Forecasted sales")
st.dataframe(forecast_df, use_container_width=True)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(hist["date"].tail(60), hist["sales"].tail(60), label="Recent historical")
ax.plot(forecast_df["date"], forecast_df["predicted_sales"], label="Forecast")
ax.set_title(f"Store {store_id}: recent history + forecast")
ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.legend()
st.pyplot(fig)
