import pandas as pd 
from pathlib import Path
from LinearRegressionFromScratch import LinearRegressionScratch
import numpy as np
from sklearn.linear_model import Ridge
def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    return 1 - (ss_res / ss_tot)

csv_path = Path(__file__).parent / "corn_county_yield_weather.csv"
df = pd.read_csv(csv_path)

print(df.shape)
print(df.columns)
print(df["year"].min(), df["year"].max())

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
    "precip_jul_sq",
    "tmax_jul_sq",
    "precip_jul-x-tmax_jul",

    "year2",
    "year3",
    "year4"
]
target_column = "yield_t_ha"
#train_df = df[df["year"] <= 2007].copy()
train_df = df[df["year"] <= 2010].copy()
"""
val_df = df[
    (df["year"] >= 2004) &
    (df["year"] <= 2007)
].copy()
"""
#test_df = df[df["year"] >= 2008].copy()
test_df = df[df["year"] >= 2018].copy()
X_train = train_df[feature_columns].to_numpy()
y_train = train_df[target_column].to_numpy()

X_test = test_df[feature_columns].to_numpy()
y_test = test_df[target_column].to_numpy()
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std

"""
X_val = val_df[feature_columns].to_numpy()
y_val = val_df[target_column].to_numpy()
X_val_scaled = (X_val - mean) / std
"""
print("X_train shape:", X_train_scaled.shape)
print("X_test shape:", X_test_scaled.shape)

print("Training feature means:")
print(X_train_scaled.mean(axis=0))

print("Training feature std:")
print(X_train_scaled.std(axis=0))

print("Training standard deviations before scaling:")
print(std)

model = LinearRegressionScratch(
    learning_rate=0.1,
    n_iterations=100000,
    lambda_=13.0
)

model.fit(X_train_scaled, y_train)

train_predictions = model.predict(X_train_scaled)
test_predictions = model.predict(X_test_scaled)

print("Weights:", model.weights_)
print("Bias:", model.bias_)

print("Starting training cost:", model.cost_history_[0])
print("Final training cost:", model.cost_history_[-1])

"""
model_0 = LinearRegressionScratch(
    learning_rate=0.1,
    n_iterations=100000,
    lambda_=14
)

model_1 = LinearRegressionScratch(
    learning_rate=0.1,
    n_iterations=100000,
    lambda_=16
)

model_10 = LinearRegressionScratch(
    learning_rate=0.1,
    n_iterations=100000,
    lambda_=17
)

model_0.fit(X_train_scaled, y_train)
model_1.fit(X_train_scaled, y_train)
model_10.fit(X_train_scaled, y_train)

pred_0 = model_0.predict(X_val_scaled)
pred_1 = model_1.predict(X_val_scaled)
pred_10 = model_10.predict(X_val_scaled)

mae_0 = np.mean(np.abs(pred_0 - y_val))
mae_1 = np.mean(np.abs(pred_1 - y_val))
mae_10 = np.mean(np.abs(pred_10 - y_val))


#print("pred MAE:", train_mae)
print("MAE14:", mae_0)
print("MAE16:", mae_1)
print("MAE17:", mae_10)
"""

train_mae = np.mean(
    np.abs(train_predictions - y_train)
)

test_mae = np.mean(
    np.abs(test_predictions - y_test)
)

train_rmse = np.sqrt(
    np.mean((train_predictions - y_train) ** 2)
)

test_rmse = np.sqrt(
    np.mean((test_predictions - y_test) ** 2)
)

print("Train MAE:", train_mae)
print("Test MAE:", test_mae)

print("Train RMSE:", train_rmse)
print("Test RMSE:", test_rmse)
print("Train R²:", r2_score(y_train, train_predictions))
print("Test R²:", r2_score(y_test, test_predictions))

baseline_prediction = np.mean(y_train)

baseline_predictions = np.full(
    shape=y_test.shape,
    fill_value=baseline_prediction
)

baseline_mae = np.mean(
    np.abs(y_test - baseline_predictions)
)

baseline_rmse = np.sqrt(
    np.mean((y_test - baseline_predictions) ** 2)
)

baseline_r2 = r2_score(
    y_test,
    baseline_predictions
)

print("Baseline MAE:", baseline_mae)
print("Baseline RMSE:", baseline_rmse)
print("Baseline R²:", baseline_r2)


print("now scikit learn results:")
sklearn_model = Ridge(alpha = 13, fit_intercept = True)
sklearn_model.fit(X_train_scaled, y_train)
sklearn_train_predictions = sklearn_model.predict(X_train_scaled)
sklearn_test_predictions = sklearn_model.predict(X_test_scaled)

sklearn_train_mae = np.mean(
    np.abs(sklearn_train_predictions - y_train)
)

sklearn_test_mae = np.mean(
    np.abs(sklearn_test_predictions - y_test)
)

sklearn_train_rmse = np.sqrt(
    np.mean((sklearn_train_predictions - y_train) ** 2)
)

sklearn_test_rmse = np.sqrt(
    np.mean((sklearn_test_predictions - y_test) ** 2)
)

sklearn_train_r2 = r2_score(
    y_train,
    sklearn_train_predictions
)

sklearn_test_r2 = r2_score(
    y_test,
    sklearn_test_predictions
)

print("Scikit-learn Ridge")
print("------------------")
print("Train MAE:", sklearn_train_mae)
print("Test MAE:", sklearn_test_mae)
print("Train RMSE:", sklearn_train_rmse)
print("Test RMSE:", sklearn_test_rmse)
print("Train R²:", sklearn_train_r2)
print("Test R²:", sklearn_test_r2)