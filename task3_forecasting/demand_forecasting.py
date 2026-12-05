import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")


def load_data() -> pd.DataFrame:
    possible_paths = [
        "../data/cleaned_supply_chain.csv",
        "../data/DataCoSupplyChainDataset.csv",
        "cleaned_supply_chain.csv",
    ]
    for path in possible_paths:
        if os.path.exists(path):
            print(f"[INFO] Loading dataset from: {path}")
            return pd.read_csv(path, encoding="latin-1")

    data_dir = "../data"
    if os.path.exists(data_dir):
        for fname in os.listdir(data_dir):
            if fname.endswith(".csv"):
                full_path = os.path.join(data_dir, fname)
                print(f"[INFO] Loading dataset from: {full_path}")
                return pd.read_csv(full_path, encoding="latin-1")

    raise FileNotFoundError("Dataset CSV not found inside '../data/'. Check your data folder.")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df


def aggregate_daily_demand(df: pd.DataFrame) -> pd.DataFrame:
    df["order_date"] = pd.to_datetime(df["order_date_dateorders"]).dt.floor("D")
    daily = (
        df.groupby("order_date", as_index=False)["order_item_quantity"]
        .sum()
        .rename(columns={"order_item_quantity": "daily_demand"})
    )
    full_idx = pd.date_range(daily["order_date"].min(), daily["order_date"].max(), freq="D")
    daily = (
        daily.set_index("order_date")
        .reindex(full_idx, fill_value=0)
        .rename_axis("order_date")
        .reset_index()
    )
    # Exclude post-Sept 2017 partial-catalog cutoff for consistent full-network forecasting
    daily = daily[daily["order_date"] <= "2017-09-30"].reset_index(drop=True)
    return daily


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["day_of_week"] = data["order_date"].dt.day_of_week
    data["day_of_month"] = data["order_date"].dt.day
    data["month"] = data["order_date"].dt.month
    data["quarter"] = data["order_date"].dt.quarter
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    day_of_year = data["order_date"].dt.day_of_year
    data["sin_day_year"] = np.sin(2 * np.pi * day_of_year / 365.25)
    data["cos_day_year"] = np.cos(2 * np.pi * day_of_year / 365.25)

    for lag in (1, 7, 14, 30):
        data[f"lag_{lag}"] = data["daily_demand"].shift(lag)

    shifted = data["daily_demand"].shift(1)
    data["rolling_mean_7"] = shifted.rolling(window=7).mean()
    data["rolling_std_7"] = shifted.rolling(window=7).std()
    data["rolling_mean_30"] = shifted.rolling(window=30).mean()

    return data.dropna().reset_index(drop=True)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1, None))) * 100
    r2 = r2_score(y_true, y_pred)
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE (%)": round(mape, 2),
        "R2": round(r2, 4),
    }


def save_plots(test_df: pd.DataFrame, preds: dict, gb_model, feature_cols: list, out_dir: str = "outputs"):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Actual vs Predicted Demand
    plt.figure(figsize=(12, 5))
    plt.plot(test_df["order_date"], test_df["daily_demand"], label="Actual Demand", color="#1F2937", linewidth=1.8)
    colors = {"Linear Regression": "#9CA3AF", "Random Forest": "#059669", "Gradient Boosting": "#2563EB"}
    styles = {"Linear Regression": "--", "Random Forest": "-.", "Gradient Boosting": "-"}
    for name, y_hat in preds.items():
        plt.plot(test_df["order_date"], y_hat, label=name, color=colors[name], linestyle=styles[name], linewidth=1.6)
    plt.title("Out-of-Time Daily Demand Forecast: Actual vs. Predicted", fontweight="bold")
    plt.xlabel("Order Date")
    plt.ylabel("Daily Order Quantity (Units)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "model_comparison_forecast.png"), dpi=300)
    plt.close()

    # 2. Feature Importance
    importances = pd.Series(gb_model.feature_importances_, index=feature_cols).sort_values(ascending=True)
    plt.figure(figsize=(9, 5))
    importances.plot(kind="barh", color="#2563EB", edgecolor="#1E3A8A")
    plt.title("Gradient Boosting Feature Importance", fontweight="bold")
    plt.xlabel("Relative Importance Score")
    plt.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=300)
    plt.close()

    # 3. Residual Diagnostics
    gb_pred = preds["Gradient Boosting"]
    residuals = test_df["daily_demand"].values - gb_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(gb_pred, residuals, alpha=0.65, color="#2563EB", edgecolor="white")
    axes[0].axhline(0, color="#DC2626", linestyle="--", linewidth=1.3)
    axes[0].set_title("Residuals vs. Predicted Demand", fontweight="bold")
    axes[0].set_xlabel("Predicted Daily Demand")
    axes[0].set_ylabel("Residual Error")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].hist(residuals, bins=20, color="#059669", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="#DC2626", linestyle="--", linewidth=1.3)
    axes[1].set_title("Residual Error Distribution", fontweight="bold")
    axes[1].set_xlabel("Forecast Error (Units)")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "residual_diagnostics.png"), dpi=300)
    plt.close()


def main():
    raw_df = standardize_columns(load_data())
    daily_df = aggregate_daily_demand(raw_df)
    feat_df = engineer_features(daily_df)

    feature_cols = [c for c in feat_df.columns if c not in ["order_date", "daily_demand"]]
    split_idx = int(len(feat_df) * 0.80)

    train_df = feat_df.iloc[:split_idx].copy()
    test_df = feat_df.iloc[split_idx:].copy()

    X_train, y_train = train_df[feature_cols], train_df["daily_demand"].values
    X_test, y_test = test_df[feature_cols], test_df["daily_demand"].values

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=4, random_state=42
        ),
    }

    results = []
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        metrics = evaluate_predictions(y_test, y_pred)
        metrics["Model"] = name
        results.append(metrics)

    results_df = pd.DataFrame(results)[["Model", "MAE", "RMSE", "MAPE (%)", "R2"]]
    print("\n=== Out-of-Time Test Set Evaluation ===")
    print(results_df.to_string(index=False))

    save_plots(test_df, predictions, models["Gradient Boosting"], feature_cols)
    test_out = test_df[["order_date", "daily_demand"]].copy()
    for name, y_pred in predictions.items():
        test_out[name.lower().replace(" ", "_") + "_pred"] = np.round(y_pred, 2)
    test_out.to_csv("outputs/forecast_predictions.csv", index=False)
    print("[INFO] Updated charts and predictions saved to 'outputs/'.")


if __name__ == "__main__":
    main()
