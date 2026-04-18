# Retail Sales Forecasting System

**Reduced retail demand forecasting error by 84.5% using XGBoost — enabling smarter inventory decisions across 10 stores and 50 products.**

Built an end-to-end forecasting pipeline on a real 913K-row public retail dataset. The system predicts daily store-level sales using engineered lag, rolling, and calendar features — achieving a **MAPE of just 1.99%** (predictions within 2% of actual demand).

---

## Problem Statement

Retail operations teams lose revenue from two sides:
- **Overstock** — tied-up capital, wastage, markdowns
- **Stockouts** — lost sales, customer churn, damaged brand trust

Accurate short-term demand forecasts are the foundation for solving both. This project builds a machine learning system that predicts **next-day store-level sales** using 5 years of historical transaction data — giving retailers actionable signals for reordering, staffing, and promo planning.

---

## Results

| Model | MAE | RMSE | MAPE (%) |
|-------|----:|-----:|---------:|
| Naive Baseline (t-1 repeat) | 355.25 | 529.62 | 12.88 |
| **XGBoost (Final)** | **59.15** | **78.88** | **1.99** |

### Key Takeaway

> **XGBoost reduced the Mean Absolute Percentage Error from 12.88% to 1.99%, an 84.5% improvement over the naive baseline.**
>
> A 1.99% MAPE means the model's daily predictions are off by less than 2% on average — accurate enough for real-world reorder-point decisions.

---

## Business Impact

| Insight | What It Means for Retail Teams |
|---------|-------------------------------|
| **MAPE < 2%** | Predictions precise enough to set automated reorder points, reducing manual inventory checks |
| **Store-level granularity** | Each store gets its own demand signal — no more one-size-fits-all ordering |
| **Weekly patterns detected** | Weekends drive ~50% higher demand than Mondays — enables smarter staffing and promo scheduling |
| **Lag-7 is the top predictor** | "Same day last week" is the strongest demand signal — validates weekly seasonality in retail |
| **Scalable pipeline** | FastAPI endpoint and Streamlit dashboard make this deployment-ready, not just a notebook exercise |

---

## Key Visualizations

### Actual vs. Predicted Sales — Store 1 (Test Period)
The model closely tracks daily demand patterns across the entire 6-month test window:

![Actual vs Predicted Sales](outputs/plots/actual_vs_pred_store1.png)

### Total Daily Sales Trend (2013–2018)
Strong annual seasonality with an upward trend — exactly the pattern lag and calendar features capture:

![Total Daily Sales Across All Stores](outputs/plots/total_daily_sales.png)

### Feature Importance
`sales_lag_7` (same-day-last-week) dominates, followed by `sales_lag_14` and `sales_lag_1`:

![Top Feature Importances](outputs/plots/feature_importance.png)

### Average Sales by Weekday
Weekends consistently outperform weekdays — weekday effects add real predictive signal:

![Average Sales by Weekday](outputs/plots/weekday_sales.png)

---

## Live Dashboard

An interactive **Streamlit dashboard** lets you select any store and forecast horizon, then visualizes historical sales alongside model predictions:

![Streamlit Forecasting Dashboard](outputs/plots/streamlit_dashboard.png)

**Launch it locally:**
```bash
streamlit run app/streamlit_app.py
```

---

## Dataset

| Property | Value |
|----------|-------|
| **Name** | Store Item Demand Forecasting Dataset |
| **Source** | [Kaggle — Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only) |
| **Mirror** | `skforecast-datasets` |
| **Rows** | 913,000 |
| **Time Range** | 2013-01-01 to 2017-12-31 |
| **Granularity** | Daily sales across 10 stores and 50 items |

---

## Approach and Methodology

### Feature Engineering

| Feature Group | Features | Rationale |
|--------------|----------|-----------|
| **Calendar** | day_of_week, month, quarter, week_of_year, day_of_month, is_weekend | Captures seasonality and weekday effects |
| **Lag** | sales_lag_1, sales_lag_7, sales_lag_14, sales_lag_28 | Recent demand is the strongest predictor |
| **Rolling Stats** | rolling_mean_7/14/28, rolling_std_7/14/28 | Smoothed trends and volatility signals |
| **Store ID** | store | Per-store demand level |

### Modeling Pipeline

1. Aggregate item-level transactions to **store-day level** totals
2. Chronological train/test split at **2017-07-01**
3. Train a naive baseline (carry-forward yesterday's sales)
4. Train **XGBoost Regressor** with the full feature set
5. Evaluate with MAE, RMSE, and MAPE
6. Save model and feature artifacts using `joblib`
7. Serve via **FastAPI** endpoint and **Streamlit** dashboard

### Tech Stack

Python | pandas | scikit-learn | XGBoost | matplotlib | FastAPI | Streamlit | joblib

---

## Project Structure

```text
retail-sales-forecasting-system/
├── api/
│   └── main.py                 # FastAPI prediction endpoint
├── app/
│   └── streamlit_app.py        # Interactive forecasting dashboard
├── data/
│   └── store_sales.csv         # Raw 913K-row dataset
├── models/
│   ├── feature_columns.pkl     # Saved feature column order
│   ├── store_daily_history.pkl # Preprocessed store-day history
│   └── xgb_sales_model.pkl    # Trained XGBoost model
├── notebooks/
│   └── retail_sales_forecasting_project.ipynb  # Full EDA and modeling notebook
├── outputs/
│   ├── future_forecast_store1.csv  # Sample 14-day forecast
│   ├── metrics.csv                 # Model comparison metrics
│   └── plots/                      # All visualizations
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Clone and install
```bash
git clone https://github.com/the-irritater/retail-sales-forecasting-system.git
cd retail-sales-forecasting-system
pip install -r requirements.txt
```

### 2. Explore the notebook
```bash
jupyter notebook notebooks/retail_sales_forecasting_project.ipynb
```

### 3. Launch the API
```bash
uvicorn api.main:app --reload
```

### 4. Launch the dashboard
```bash
streamlit run app/streamlit_app.py
```

---

## Resume Bullets

- Built an end-to-end retail sales forecasting system using Python and XGBoost, achieving **MAPE = 1.99%** (84.5% improvement over baseline) on 913K daily transactions across 10 stores.
- Engineered lag, rolling-window, and calendar features for time-series demand prediction, benchmarked against naive baseline using MAE, RMSE, and MAPE.
- Deployed model via FastAPI REST endpoint and interactive Streamlit dashboard for real-time store-level forecasting.

---

## Author

**Sanman Kadam**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Sanman%20Kadam-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/sanman-kadam-7a4990374/)
[![GitHub](https://img.shields.io/badge/GitHub-the--irritater-black?style=flat&logo=github)](https://github.com/the-irritater)
