"""
Export script: prepares all CSV files needed for the Power BI dashboard.
Run once: python export_for_powerbi.py
Outputs go to ./powerbi_data/
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

OUT = Path("powerbi_data")
OUT.mkdir(exist_ok=True)

# ── 1. Load raw data ─────────────────────────────────────────────────────────
print("Loading raw data...")
df = pd.read_csv("AirQuality.csv", sep=";", decimal=",", na_values=[""])
df.dropna(how="all", inplace=True)
df.dropna(axis=1, how="all", inplace=True)

# ── 2. Missing value summary (before cleaning) ───────────────────────────────
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
missing_neg200 = (df[numeric_cols] == -200).sum().reset_index()
missing_neg200.columns = ["Column", "Missing_Count"]
missing_neg200["Total_Rows"] = len(df)
missing_neg200["Missing_Pct"] = (missing_neg200["Missing_Count"] / len(df) * 100).round(2)
missing_neg200.to_csv(OUT / "missing_values.csv", index=False)
print(f"  Saved missing_values.csv ({len(missing_neg200)} columns)")

# ── 3. Clean data ─────────────────────────────────────────────────────────────
print("Cleaning data...")
df_clean = df.copy()
df_clean.replace(-200, np.nan, inplace=True)
df_clean.dropna(inplace=True)
df_clean.drop(columns=["NMHC(GT)"], errors="ignore", inplace=True)

# Parse datetime
df_clean["DateTime"] = pd.to_datetime(
    df_clean["Date"] + " " + df_clean["Time"].str.replace(".", ":"),
    format="%d/%m/%Y %H:%M:%S", errors="coerce"
)
df_clean.dropna(subset=["DateTime"], inplace=True)
df_clean["Hour"] = df_clean["DateTime"].dt.hour
df_clean["Month"] = df_clean["DateTime"].dt.month
df_clean["Month_Name"] = df_clean["DateTime"].dt.strftime("%b")
df_clean["Season"] = df_clean["Month"].map({
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn"
})

# ── 4. Main cleaned dataset ───────────────────────────────────────────────────
keep_cols = [
    "DateTime", "Date", "Time", "Hour", "Month", "Month_Name", "Season",
    "CO(GT)", "PT08.S1(CO)", "C6H6(GT)", "PT08.S2(NMHC)",
    "NOx(GT)", "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)",
    "PT08.S5(O3)", "T", "RH", "AH"
]
keep_cols = [c for c in keep_cols if c in df_clean.columns]
df_export = df_clean[keep_cols].copy()
df_export.to_csv(OUT / "air_quality_cleaned.csv", index=False)
print(f"  Saved air_quality_cleaned.csv ({len(df_export):,} rows)")

# ── 5. Hourly averages ────────────────────────────────────────────────────────
hourly = df_clean.groupby("Hour")[["CO(GT)", "NOx(GT)", "NO2(GT)", "T", "RH"]].mean().round(4).reset_index()
hourly.to_csv(OUT / "hourly_averages.csv", index=False)
print(f"  Saved hourly_averages.csv")

# ── 6. Monthly averages ───────────────────────────────────────────────────────
monthly = df_clean.groupby(["Month", "Month_Name"])[["CO(GT)", "NOx(GT)", "NO2(GT)", "T", "RH"]].mean().round(4).reset_index()
monthly = monthly.sort_values("Month")
monthly.to_csv(OUT / "monthly_averages.csv", index=False)
print(f"  Saved monthly_averages.csv")

# ── 7. Seasonal averages ──────────────────────────────────────────────────────
seasonal = df_clean.groupby("Season")[["CO(GT)", "NOx(GT)", "NO2(GT)", "T", "RH"]].mean().round(4).reset_index()
seasonal.to_csv(OUT / "seasonal_averages.csv", index=False)
print(f"  Saved seasonal_averages.csv")

# ── 8. Correlation matrix ─────────────────────────────────────────────────────
poll_cols = ["CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)", "T", "RH", "AH"]
poll_cols = [c for c in poll_cols if c in df_clean.columns]
corr = df_clean[poll_cols].corr().round(4)
corr.index.name = "Variable"
corr_long = corr.stack().reset_index()
corr_long.columns = ["Variable_A", "Variable_B", "Correlation"]
corr_long.to_csv(OUT / "correlation_matrix.csv", index=False)
print(f"  Saved correlation_matrix.csv")

# ── 9. ML model — predictions ─────────────────────────────────────────────────
print("Running ML model...")
features = ["NOx(GT)", "NO2(GT)", "T", "RH"]
target = "CO(GT)"
ml_df = df_clean[features + [target]].dropna()

scaler = MinMaxScaler()
X = scaler.fit_transform(ml_df[features])
y = ml_df[target].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, max_depth=10,
                              min_samples_split=5, min_samples_leaf=2, random_state=42)
model.fit(X_train, y_train)
print("  Trained model")

y_pred = model.predict(X_test)

# Actual vs Predicted
pred_df = pd.DataFrame({"Actual_CO": y_test, "Predicted_CO": y_pred})
pred_df["Residual"] = pred_df["Actual_CO"] - pred_df["Predicted_CO"]
pred_df.to_csv(OUT / "actual_vs_predicted.csv", index=False)
print(f"  Saved actual_vs_predicted.csv ({len(pred_df):,} rows)")

# Model metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
metrics_df = pd.DataFrame([
    {"Metric": "MAE",  "Value": round(mae, 4),  "Label": f"{mae:.4f}"},
    {"Metric": "RMSE", "Value": round(rmse, 4), "Label": f"{rmse:.4f}"},
    {"Metric": "R² Score", "Value": round(r2, 4), "Label": f"{r2*100:.1f}%"},
    {"Metric": "Train Rows", "Value": len(X_train), "Label": str(len(X_train))},
    {"Metric": "Test Rows",  "Value": len(X_test),  "Label": str(len(X_test))},
])
metrics_df.to_csv(OUT / "model_metrics.csv", index=False)
print(f"  Saved model_metrics.csv  →  R²={r2:.4f}, MAE={mae:.4f}, RMSE={rmse:.4f}")

# Feature importance
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_.round(4)
}).sort_values("Importance", ascending=False)
importance_df.to_csv(OUT / "feature_importance.csv", index=False)
print(f"  Saved feature_importance.csv")

# ── 10. KPI summary ───────────────────────────────────────────────────────────
kpis = pd.DataFrame([
    {"KPI": "Avg CO (mg/m³)",      "Value": round(df_clean["CO(GT)"].mean(), 3)},
    {"KPI": "Max CO (mg/m³)",      "Value": round(df_clean["CO(GT)"].max(), 3)},
    {"KPI": "Avg NOx (ppb)",       "Value": round(df_clean["NOx(GT)"].mean(), 1)},
    {"KPI": "Avg NO2 (µg/m³)",     "Value": round(df_clean["NO2(GT)"].mean(), 1)},
    {"KPI": "Avg Temperature (°C)","Value": round(df_clean["T"].mean(), 1)},
    {"KPI": "Avg Humidity (%)",    "Value": round(df_clean["RH"].mean(), 1)},
    {"KPI": "Total Readings",      "Value": len(df_clean)},
    {"KPI": "Date Range Start",    "Value": str(df_clean["DateTime"].min().date())},
    {"KPI": "Date Range End",      "Value": str(df_clean["DateTime"].max().date())},
    {"KPI": "Model R² (%)",        "Value": round(r2 * 100, 1)},
])
kpis.to_csv(OUT / "kpi_summary.csv", index=False)
print(f"  Saved kpi_summary.csv")

# ── Done ──────────────────────────────────────────────────────────────────────
print(f"\nAll files saved to ./{OUT}/")
print("Import all CSVs into Power BI Desktop to build your dashboard.")
