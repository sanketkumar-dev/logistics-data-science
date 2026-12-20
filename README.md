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

## Task 4: Supply Chain Network Optimization

**Goal:** Formulate and solve a Multi-Echelon Mixed-Integer Linear Programming (MILP) distribution model in Python (`scipy.optimize.milp`) to minimize end-to-end logistics costs.

**What I did**
- Extracted empirical monthly regional demand (`order_item_quantity`) and shipping lead times (`days_for_shipping_real`) from `dataco_cleaned.csv`.
- Built a constrained MILP model optimizing binary warehouse activation (`WH_NorthAmerica`, `WH_Europe`, `WH_AsiaPacific`), market routing, and shipping tier selection across 4 operational scenarios.
- Generated scenario comparison tables, cost breakdown plots, and a self-contained technical report (`reports/Task4_Network_Optimization_Report.docx`).

**Result:** Achieved global optimality across all scenarios—Baseline cost of **$161,788.10** ($15.17/unit at 3.6d SLA), Strict 2.7d SLA at **$174,870.68**, +20% Peak Surge at **$202,261.29**, and Europe Hub Disruption at **$163,870.10**.

## Tools
Python, pandas, NumPy, SciPy, Matplotlib, Seaborn, scikit-learn, Jupyter Notebook

## Task 5: Simulation and Scenario Analysis for Logistics Operations

**Goal:** Build an empirical Monte Carlo continuous-review `(s, Q)` inventory and fulfillment simulation in Python (`task5_simulation/logistics_simulation.py`) to evaluate cost, fill rate, and lead-time SLA resilience.

**What I did**

- Calibrated daily demand (`order_item_quantity`), weekday seasonality, and lognormal replenishment lead times (`days_for_shipping_real`) from `data/dataco_cleaned.csv` across `WH_NorthAmerica` (`306.61/d`, `3.50d`), `WH_Europe` (`296.69/d`, `3.49d`), and `WH_AsiaPacific` (`214.01/d`, `3.50d`).
- Simulated 5 operational scenarios over a 90-day horizon with 1,000 replications each (`5,000` total runs, `RNG_SEED = 42`).
- Generated replication and summary CSVs, 4 diagnostic charts, and `reports/Task5_Simulation_Report.docx`.

**Result:** Baseline mean 90-day cost of **$1,319,222.87** (`98.49%` fill rate, `70.29%` OTD `<= 4.0d`), Dynamic Safety Stock at **$1,356,435.11** (`99.58%` fill rate), +20% Peak Surge at **$1,656,359.36** (`62.16%` OTD), Europe Hub Disruption at **$1,446,980.28** (`60.88%` OTD), and Hybrid Safety + Express Routing at **$1,557,707.83** (`99.85%` fill rate, `84.16%` OTD).

## Task 6: Integrated Data Science Project for Logistics Efficiency Improvement

**Goal:** Build an end-to-end capstone pipeline (`task6_integrated/integrated_pipeline.py`) integrating data quality auditing, exploratory bottleneck analysis, chronological demand forecasting, constrained network optimization, and Task 5 Monte Carlo risk simulation.

**What I did**

- Audited `data/dataco_cleaned.csv` across `WH_NorthAmerica`, `WH_Europe`, and `WH_AsiaPacific` and quantified late-delivery risk across all four shipping tiers.
- Trained `Ridge Regression`, `Random Forest`, and `Gradient Boosting` on a strict chronological 80/20 split using 14 lagged, rolling, calendar, and Fourier features on a daily zero-filled calendar grid (`asfreq("D", fill_value=0.0)`).
- Passed the 30-day demand forecast (`11,927.9` monthly units) into a `scipy.optimize.milp` distribution model across 4 SLA scenarios and generated 4 diagnostic charts plus `reports/Task6_Integrated_Capstone_Report.docx`.

**Result:** On the zero-filled daily calendar test grid, `Ridge Regression` led (`MAE = 172.47`, `RMSE = 216.12`, `MAPE = 235.00%`, `R² = -1.2508`), highlighting sparse/zero-demand tail days compared to Task 3's active-day benchmark (`~11.75%` MAPE). Forecast-driven optimization solved to optimality across all 4 scenarios: Baseline 3.6d SLA at **$189,794.04** (`$15.91/unit`), 3.2d SLA at **$202,714.37** (`$17.00/unit`), +15% Surge 3.0d SLA at **$240,652.19** (`$17.54/unit`), and Strict 2.6d SLA at **$223,099.12** (`$18.70/unit`).
