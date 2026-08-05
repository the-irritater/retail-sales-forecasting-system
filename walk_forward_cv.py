"""
Time-Series Walk-Forward Cross-Validation Module
=================================================
Implements expanding-window cross-validation to evaluate forecasting performance
against a Naive Persistence Baseline (sales(t) = sales(t-1)).

Usage:
    python walk_forward_cv.py
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error


def generate_synthetic_sales_data(days: int = 180) -> pd.DataFrame:
    """Generate daily time-series sales data with trend and weekly seasonality."""
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=days, freq="D")
    
    trend = np.linspace(500, 1200, days)
    seasonality = 200 * np.sin(2 * np.pi * np.arange(days) / 7)
    noise = np.random.normal(0, 50, days)
    
    sales = np.maximum(100, trend + seasonality + noise)
    
    df = pd.DataFrame({"Date": dates, "Sales": np.round(sales, 2)})
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["IsWeekend"] = df["DayOfWeek"].isin([5, 6]).astype(int)
    
    # Create lag features
    df["Lag_1"] = df["Sales"].shift(1)
    df["Lag_7"] = df["Sales"].shift(7)
    df["Rolling_Mean_7"] = df["Sales"].shift(1).rolling(window=7).mean()
    
    return df.dropna().reset_index(drop=True)


def evaluate_walk_forward(df: pd.DataFrame, initial_train_size: int = 60, horizon: int = 7):
    print("=" * 65)
    print("TIME-SERIES WALK-FORWARD CROSS-VALIDATION EVALUATION")
    print("=" * 65)

    n_samples = len(df)
    naive_errors = []
    model_errors = []
    
    feature_cols = ["Lag_1", "Lag_7", "Rolling_Mean_7", "DayOfWeek", "IsWeekend"]

    for i in range(initial_train_size, n_samples - horizon + 1, horizon):
        train = df.iloc[:i]
        test = df.iloc[i : i + horizon]

        # 1. Naive Persistence Baseline (Predict last known sales value)
        last_known = train["Sales"].iloc[-1]
        naive_preds = np.full(shape=len(test), fill_value=last_known)

        # 2. Linear Regression Forecast Model
        X_train, y_train = train[feature_cols], train["Sales"]
        X_test, y_test = test[feature_cols], test["Sales"]

        model = LinearRegression()
        model.fit(X_train, y_train)
        model_preds = model.predict(X_test)

        # Record Errors
        for actual, n_pred, m_pred in zip(y_test, naive_preds, model_preds):
            naive_errors.append((actual, n_pred))
            model_errors.append((actual, m_pred))

    # Calculate Overall Metrics
    naive_actuals, naive_predictions = zip(*naive_errors)
    model_actuals, model_predictions = zip(*model_errors)

    naive_rmse = np.sqrt(mean_squared_error(naive_actuals, naive_predictions))
    naive_mae = mean_absolute_error(naive_actuals, naive_predictions)

    model_rmse = np.sqrt(mean_squared_error(model_actuals, model_predictions))
    model_mae = mean_absolute_error(model_actuals, model_predictions)

    results_df = pd.DataFrame([
        {"Model": "Naive Persistence Baseline (Lag 1)", "RMSE": round(naive_rmse, 2), "MAE": round(naive_mae, 2), "Error_Reduction_Pct": "0.0%"},
        {"Model": "Linear Regression + Seasonality Lags", "RMSE": round(model_rmse, 2), "MAE": round(model_mae, 2), "Error_Reduction_Pct": f"{((naive_rmse - model_rmse)/naive_rmse)*100:.1f}%"},
    ])

    print("\nWalk-Forward Cross-Validation Results Summary:")
    print(results_df.to_string(index=False))

    output_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "walk_forward_cv_results.csv")
    results_df.to_csv(out_file, index=False)
    print(f"\nSaved cross-validation results to {out_file}")


if __name__ == "__main__":
    sales_df = generate_synthetic_sales_data(days=180)
    evaluate_walk_forward(sales_df)
