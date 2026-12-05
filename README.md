# Logistics Data Science Analyst Internship

Virtual internship project (YuvaIntern, Nov-Dec 2026) using the public DataCo Smart Supply Chain dataset (180,519 rows, 53 columns).

## Task 1: Data Collection and Cleaning

**Goal:** Load a public logistics dataset, find data quality problems, clean them, and validate the result.

**What I did**
- Loaded the CSV with pandas (`encoding="latin-1"`) and audited data quality.
- Cleaned duplicates, missing values, empty columns, and standardized datatypes/columns.
- Validated business logic (no negative sales, valid dates, consistent delivery status).

**Result:** 180,519 rows / 53 columns -> 180,516 rows / 48 columns, 0 missing values (54.8% late deliveries identified).

## Task 2: Exploratory Data Analysis (EDA)

**Goal:** Perform EDA and create visualizations to uncover operational bottlenecks, shipping delays, and sales trends.

**What I did**
- Analyzed summary stats, distributions, and late delivery patterns across regions, customer segments, and shipping classes (`Standard`, `Second`, `First`, `Same Day`).
- Generated high-resolution Matplotlib and Seaborn visualizations to highlight pain points.

**Result:** Pinpointed key delay drivers by shipping mode and peak order periods with actionable recommendations.

## Task 3: Predictive Modeling for Demand Forecasting

**Goal:** Build and benchmark supervised machine learning models to forecast daily logistics demand (`order_item_quantity`).

**What I did**
- Aggregated cleaned records into a daily series with a strict chronological 80/20 train-test split.
- Engineered 14 leakage-free features (calendar indicators, Fourier terms, lags, and rolling stats).
- Benchmarked Linear Regression, Random Forest, and Gradient Boosting using MAE, RMSE, MAPE, and R².

**Result:** Random Forest and Gradient Boosting captured weekly cycles achieving ~11.75% MAPE on test data.

## Tools
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter Notebook
