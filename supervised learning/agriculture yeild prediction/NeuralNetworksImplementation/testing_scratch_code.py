import numpy as np
import pandas as pd
import os 
import random
from pathlib import Path
from neural_network_scratch import NeuralNetworkScratch 

# 3 inputs - 8 neurons - 4 neurons - 1 output
#three features, five examples.
# Each COLUMN represents one example.
csv_path = Path(__file__).parent / "corn_county_yield_weather.csv"
df = pd.read_csv(csv_path)

print("Dataset shape:", df.shape)
print("Available years:", df["year"].min(), "to", df["year"].max())

# 2. Define Base Feature Columns 
# (Starting with raw features; we will use the neural network and diagnostics 
# to determine if we need higher-order terms or deeper architecture!)
feature_columns = [
    "year",
    "precip_gs_mm",
    "tmean_gs_c",
    "precip_jul_mm",
    "tmax_jul_c"
]

target_column = "yield_t_ha"

#3.Chronological Split
#Rule from Course2: For temporal data, random splitting leaks future information 
#into the past. We must split chronologically[span_2](start_span)[span_2](end_span).
train_df = df[df["year"] <= 2010].copy()
cv_df = df[(df["year"] >= 2011) & (df["year"] <= 2017)].copy()
test_df = df[df["year"] >= 2018].copy()
"""
X_train = train_df[feature_columns].to_numpy()
y_train = train_df[target_column].to_numpy()

X_cv = cv_df[feature_columns].to_numpy()
y_cv = cv_df[target_column].to_numpy()

X_test = test_df[feature_columns].to_numpy()
y_test = test_df[target_column].to_numpy()

X = np.array([
    [1.0, 2.0, 3.0, 4.0, 5.0],
    [2.0, 1.0, 0.0, 3.0, 4.0],
    [0.5, 1.5, 2.5, 3.5, 4.5]
])
"""
# Keeping the examples as rows while calculating feature statistics.
X_train_raw = train_df[feature_columns].to_numpy(dtype=float)
y_train_raw = train_df[target_column].to_numpy(dtype=float)

X_mean = X_train_raw.mean(axis=0)
X_std = X_train_raw.std(axis=0)

# Preventing division by zero if a feature is constant.
X_std[X_std == 0] = 1.0

# Standardizing the inputs, transposed to match network's convention.
X_train = ((X_train_raw - X_mean) / X_std).T

y_train = y_train_raw.reshape(1, -1)

print("X_train shape:", X_train.shape)
print("Feature means after scaling:", X_train.mean(axis=1))
print("Feature standard deviations:", X_train.std(axis=1))
y_train = (
    train_df[target_column]
    .to_numpy(dtype=float)
    .reshape(1, -1)
)

model = NeuralNetworkScratch(
    layer_sizes=[X_train.shape[0], 8, 4, 1],
    activations=["relu", "relu", "linear"],
    learning_rate=0.01,
    seed=100
)

history = model.fit(
    X_train,
    y_train,
    epochs=1000,
    verbose=True,
    print_every=100
)

y_pred_train, _ = model.forward(X_train)

final_train_loss = model.compute_loss(
    y_pred_train,
    y_train
)

print("Initial recorded loss(MSE):", history[0])
print("Final training loss(MSE):", final_train_loss)

print("Actual yields:    ", y_train[0, :10])
print("Predicted yields: ", y_pred_train[0, :10])


y_test = test_df[target_column].to_numpy()

# Converting testing features to Numpy.
X_test_raw = test_df[feature_columns].to_numpy(dtype=float)

# Applying the training set scaling parameters.
X_test = ((X_test_raw - X_mean) / X_std).T

# Preparing targets.
y_test = (
    test_df[target_column]
    .to_numpy(dtype=float)
    .reshape(1, -1)
)

# Predicting without changing model parameters.
y_test_pred = model.predict(X_test)

# Calculating testing metrics(no validation).
test_mse = model.compute_loss(y_test_pred, y_test)
test_rmse = np.sqrt(test_mse)

print("Training MSE:", model.compute_loss(
    model.predict(X_train), y_train
))
print("Training RMSE:", np.sqrt(model.compute_loss(
    model.predict(X_train), y_train
)))
print("Validation MSE:", test_mse)
print("Validation RMSE:", test_rmse)