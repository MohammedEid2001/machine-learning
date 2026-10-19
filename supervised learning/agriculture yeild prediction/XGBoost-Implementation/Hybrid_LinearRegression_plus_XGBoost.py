import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

#Loading and spliting the data
csv_path = Path(__file__).parent / "corn_county_yield_weather.csv"
df = pd.read_csv(csv_path)

feature_columns = [
    "year",
    "precip_gs_mm",
    "tmean_gs_c",
    "precip_jul_mm",
    "tmax_jul_c"
]
target_column = "yield_t_ha"

train_df = df[df["year"] <= 2010].copy()
cv_df = df[(df["year"] >= 2011) & (df["year"] <= 2017)].copy()
test_df = df[df["year"] >= 2018].copy()

X_train = train_df[feature_columns].to_numpy()
y_train = train_df[target_column].to_numpy()
X_cv = cv_df[feature_columns].to_numpy()
y_cv = cv_df[target_column].to_numpy()
X_test = test_df[feature_columns].to_numpy()
y_test = test_df[target_column].to_numpy()

#now we de-Trend the target variable (linear regression trend)
print("TRAINING LINEAR TREND MODEL")
trend_model = LinearRegression()
train_years = train_df[["year"]].to_numpy()
cv_years = cv_df[["year"]].to_numpy()
test_years = test_df[["year"]].to_numpy()

trend_model.fit(train_years, y_train)

print(f"Learned trend slope (yield increase per year): {trend_model.coef_[0]:.4f} tons/ha per year")
print(f"Learned trend intercept: {trend_model.intercept_:.4f}\n")

# Calculating baseline trends
y_train_trend = trend_model.predict(train_years)
y_cv_trend = trend_model.predict(cv_years)
y_test_trend = trend_model.predict(test_years)

# evaluating how well just the trend model alone does on the test set
trend_test_mae = np.mean(np.abs(y_test_trend - y_test))
trend_test_rmse = np.sqrt(np.mean((y_test_trend - y_test) ** 2))
print(f"Pure linear trend model test MAE : {trend_test_mae:.4f}")
print(f"Pure linear trend model test RMSE: {trend_test_rmse:.4f}\n")

# computing the residuals (actual yield minus the linear trend)
y_train_resid = y_train - y_train_trend
y_cv_resid = y_cv - y_cv_trend


"""
df["precip_jul_sq"] = df["precip_jul_mm"]**2
df["tmax_jul_sq"]= df["tmax_jul_c"]**2
df["precip_jul-x-tmax_jul"]=  df["precip_jul_mm"] * df["tmax_jul_c"]

df["year2"]= df["year"]*df["precip_jul_mm"]
df["year3"] = df["year"]*df["tmax_jul_c"]
df["year4"] =df["year"]* df["precip_jul_mm"] * df["tmax_jul_c"]
"""

feature_columns = [
    "precip_gs_mm",
    "tmean_gs_c",
    "precip_jul_mm",
    "tmax_jul_c",
    #"precip_jul_sq",
    #"tmax_jul_sq",
    #"precip_jul-x-tmax_jul",
]
target_column = "yield_t_ha"

train_df = df[df["year"] <= 2010].copy()
cv_df = df[(df["year"] >= 2011) & (df["year"] <= 2017)].copy()
test_df = df[df["year"] >= 2018].copy()

X_train = train_df[feature_columns].to_numpy()
y_train = train_df[target_column].to_numpy()
X_cv = cv_df[feature_columns].to_numpy()
y_cv = cv_df[target_column].to_numpy()
X_test = test_df[feature_columns].to_numpy()
y_test = test_df[target_column].to_numpy()

#feature scaling and XGBoost on tesiduals
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_cv_scaled = scaler.transform(X_cv)
X_test_scaled = scaler.transform(X_test)

print("TRAINING XGBOOST ON WEATHER RESIDUALS")
xgb_model = XGBRegressor(
    n_estimators=900,
    learning_rate=0.002,
    max_depth=6,
    random_state=100
)

xgb_model.fit(
    X_train_scaled, y_train_resid,
    eval_set=[(X_cv_scaled, y_cv_resid)],
    verbose=False
)
print("XGBoost training completed\n")

#reassemble and evaluate final hybrid model
print("FINAL HYBRID MODEL EVALUATION")
test_pred_residuals = xgb_model.predict(X_test_scaled)
test_predictions = test_pred_residuals + y_test_trend

xgb_test_mae = np.mean(np.abs(test_predictions - y_test))
xgb_test_rmse = np.sqrt(np.mean((test_predictions - y_test) ** 2))

print(f"Hybrid Model (Trend + XGBoost Residuals) Test MAE : {xgb_test_mae:.4f}")
print(f"Hybrid Model (Trend + XGBoost Residuals) Test RMSE: {xgb_test_rmse:.4f}\n")

#print a sample comparison table
# -------------------------------------------------------------
print("SAMPLE PREDICTIONS (First 5 Rows of Test Set)")
sample_comparison = pd.DataFrame({
    "Year": test_df["year"].values[:5],
    "Actual Yield": y_test[:5],
    "Trend Baseline": y_test_trend[:5],
    "XGBoost Residual": test_pred_residuals[:5],
    "Final Prediction": test_predictions[:5],
    "Absolute Error": np.abs(test_predictions[:5] - y_test[:5])
})
print(sample_comparison.to_string(index=False))