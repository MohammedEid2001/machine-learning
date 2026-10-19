import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

# 1. Load and Split Data Chronologically (Same split as our Neural Network)
csv_path = Path(__file__).parent / "corn_county_yield_weather.csv"
df = pd.read_csv(csv_path)
"""
df["precip_jul_sq"] = df["precip_jul_mm"]**2
df["tmax_jul_sq"]= df["tmax_jul_c"]**2
df["precip_jul-x-tmax_jul"]=  df["precip_jul_mm"] * df["tmax_jul_c"]

df["year2"]= df["year"]*df["precip_jul_mm"]
df["year3"] = df["year"]*df["tmax_jul_c"]
df["year4"] =df["year"]* df["precip_jul_mm"] * df["tmax_jul_c"]

feature_columns = [
    "year",
    "precip_gs_mm",
    "tmean_gs_c",
    "precip_jul_mm",
    "tmax_jul_c",
#    "precip_jul_sq",
#    "tmax_jul_sq",
#    "precip_jul-x-tmax_jul",

#    "year2",
#    "year3",
#    "year4"
]"""
feature_columns = ["year", "precip_gs_mm", "tmean_gs_c", "precip_jul_mm", "tmax_jul_c"]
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

#Leakage free feature scaling 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_cv_scaled = scaler.transform(X_cv)
X_test_scaled = scaler.transform(X_test)

#Initializing XGBoost regressor
# Following Course 2 guidelines for tree ensembles
xgb_model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    random_state=100
)
#Training with early stopping on the CV set to prevent overfitting
xgb_model.fit(
    X_train_scaled, y_train,
    eval_set=[(X_cv_scaled, y_cv)],
    verbose=False
)

#evaluating on the test Set
test_predictions = xgb_model.predict(X_test_scaled)

xgb_test_mae = np.mean(np.abs(test_predictions - y_test))
xgb_test_rmse = np.sqrt(np.mean((test_predictions - y_test) ** 2))

print("XGBoost Test Set Performance:")
print(f"Test MAE : {xgb_test_mae:.4f}")
print(f"Test RMSE: {xgb_test_rmse:.4f}")
