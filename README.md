# Retail Sales Forecasting System

An end-to-end **retail sales forecasting project** built with Python, XGBoost, FastAPI, and Streamlit-style app scaffolding.

## Project overview

This project forecasts **daily sales at the store level** using a real public retail dataset.  
The raw dataset contains **913,000 daily sales rows** from **2013-01-01 to 2017-12-31** for **50 items across 10 stores**. The notebook aggregates those transactions into store-level daily demand, engineers time-series features, trains an XGBoost model, compares it against a naive baseline, and saves deployment-ready model artifacts. Dataset metadata and source are documented in the `skforecast-datasets` repository, which mirrors Kaggle's Store Item Demand Forecasting Challenge.  

## Business problem

Retail teams need short-term demand forecasts to improve:
- inventory planning
- staffing decisions
- revenue tracking
- store-level monitoring

This project predicts **next-day store sales** using historical demand and calendar features.

## Dataset

- **Dataset:** Store Item Demand Forecasting dataset
- **Public mirror:** `skforecast-datasets`
- **Original source:** Kaggle – Store Item Demand Forecasting Challenge
- **Rows:** 913,000
- **Columns:** `date`, `store`, `item`, `sales`

## Tech stack

- Python
- pandas
- matplotlib
- scikit-learn
- XGBoost
- joblib
- FastAPI
- Streamlit

## Project structure

```text
retail_sales_forecasting_project/
├── api/
│   └── main.py
├── app/
│   └── streamlit_app.py
├── data/
│   └── store_sales.csv
├── models/
│   ├── feature_columns.pkl
│   ├── store_daily_history.pkl
│   └── xgb_sales_model.pkl
├── notebooks/
│   └── retail_sales_forecasting_project.ipynb
├── outputs/
│   ├── future_forecast_store1.csv
│   ├── metrics.csv
│   └── plots/
├── requirements.txt
└── README.md
```

## Workflow

1. Load the real retail demand dataset
2. Aggregate item-level rows into **daily store-level sales**
3. Perform exploratory data analysis
4. Engineer lag, rolling, and calendar features
5. Train a naive baseline and an XGBoost regressor
6. Evaluate using MAE, RMSE, and MAPE
7. Save the trained model and feature artifacts
8. Expose the project through API and app files

## Modeling approach

### Target
- `sales` aggregated to the **store-day** level

### Features
- store ID
- weekday
- month
- quarter
- week of year
- day of month
- weekend indicator
- lag sales: 1, 7, 14, 28 days
- rolling mean and rolling standard deviation: 7, 14, 28 days

### Split strategy
Chronological split:
- Train: before 2017-07-01
- Test: from 2017-07-01 onward

## Results

| Model | MAE | RMSE | MAPE (%) |
|------|----:|-----:|---------:|
| Naive (t-1 sales) | 355.25 | 529.62 | 12.88 |
| XGBoost | 59.15 | 78.88 | 1.99 |

### Interpretation
The XGBoost model strongly outperformed the naive baseline, which shows that lag and calendar features capture meaningful demand patterns. In this project, **recent sales history and rolling statistics** were among the most important predictors.

## Key insights

- Retail demand shows strong repeating temporal patterns.
- Weekday effects matter, so calendar variables add signal.
- Short-term lag features are highly predictive for store sales.
- A tree-based model can outperform a simple carry-forward baseline by a large margin.

## How to run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Open the notebook
```bash
jupyter notebook notebooks/retail_sales_forecasting_project.ipynb
```

### 3. Run the API
```bash
uvicorn api.main:app --reload
```

### 4. Run the app
```bash
streamlit run app/streamlit_app.py
```

## Resume bullets

- Built an end-to-end retail sales forecasting system using Python and XGBoost to predict daily store-level demand from a real public retail dataset.
- Engineered lag, rolling, and calendar-based features for time-series forecasting and benchmarked performance using MAE, RMSE, and MAPE.
- Saved deployment-ready model artifacts and added FastAPI and Streamlit scaffolding for serving forecasts and visualizing results.

## Author

**Sanman Kadam**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Sanman%20Kadam-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/sanman-kadam-7a4990374/)
[![GitHub](https://img.shields.io/badge/GitHub-the--irritater-black?style=flat&logo=github)](https://github.com/the-irritater)
