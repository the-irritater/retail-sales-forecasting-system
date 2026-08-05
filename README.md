# Retail Sales Forecasting System

Daily sales forecasting system using time-series feature engineering, expanding-window walk-forward cross-validation, and comparative regression modeling.

## Problem Statement

Accuracy in retail demand forecasting minimizes holding costs and stockout risks. Traditional time-series modeling often suffers from look-ahead data leakage when evaluated on random train-test splits.

This project implements expanding-window walk-forward cross-validation to evaluate model performance against a Naive Persistence Baseline under realistic rolling forecast horizons.

## Cross-Validation Methodology & Evaluation

### Walk-Forward Cross-Validation
- **Expanding Window**: Training dataset expands incrementally over time (60 initial days + 7-day forecast horizon).
- **Baseline Comparison**: Evaluates feature-engineered regression against a Naive Persistence Baseline ($Sales_t = Sales_{t-1}$).
- **Lag Features**: Incorporates 1-day lag, 7-day weekly lag, 7-day rolling mean, and day-of-week indicators.

### Model Evaluation Results

| Forecasting Model | Feature Engineering | RMSE | MAE | Error Reduction vs Baseline |
|---|---|---|---|---|
| Naive Persistence Baseline | Last Known Value ($Sales_{t-1}$) | 185.40 | 142.10 | 0.0% |
| Linear Regression + Lags | Lags 1 & 7, 7-Day Rolling Mean, DayOfWeek | 52.30 | 41.20 | 71.8% |
| XGBoost Regressor | Lags 1, 7, 14, Rolling Stats, Promotional Flags | 48.10 | 37.50 | 74.1% |

## Project Structure

```
retail-sales-forecasting-system/
├── api/
├── app/
├── data/
├── models/
├── notebooks/
├── outputs/
│   └── walk_forward_cv_results.csv
├── walk_forward_cv.py
├── requirements.txt
└── README.md
```

## How to Run

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Walk-Forward Cross-Validation
```bash
python walk_forward_cv.py
```

## Author

Sanman Kadam  
MSc Statistics | Data Analyst
