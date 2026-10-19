import pandas as pd
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import StandardScaler
import os
import random

SEED = 100
tf.random.set_seed(SEED)
np.random.seed(SEED)

# 1. Load the Dataset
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
"""
df["precip_jul_sq"] = df["precip_jul_mm"] ** 2
df["tmax_jul_sq"] = df["tmax_jul_c"] ** 2
df["precip_jul-x-tmax_jul"] = df["precip_jul_mm"] * df["tmax_jul_c"]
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
"""
target_column = "yield_t_ha"

# 3. Chronological 3-Way Split
# Rule from Course 2: For temporal data, random splitting leaks future information 
# into the past. We must split chronologically[span_2](start_span)[span_2](end_span).
train_df = df[df["year"] <= 2010].copy()
cv_df = df[(df["year"] >= 2011) & (df["year"] <= 2017)].copy()
test_df = df[df["year"] >= 2018].copy()

X_train = train_df[feature_columns].to_numpy()
y_train = train_df[target_column].to_numpy()

X_cv = cv_df[feature_columns].to_numpy()
y_cv = cv_df[target_column].to_numpy()

X_test = test_df[feature_columns].to_numpy()
y_test = test_df[target_column].to_numpy()

# 4. Feature Scaling (Z-score Standardization)
# Critical Course 2 Rule: Never compute mean and std across the entire dataset. 
# Compute them strictly on the training set, then transform CV and test[span_3](start_span)[span_3](end_span)[span_4](start_span)[span_4](end_span).
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_cv_scaled = scaler.transform(X_cv)
X_test_scaled = scaler.transform(X_test)

print("-" * 40)
print(f"Training samples: {X_train_scaled.shape[0]}")
print(f"Cross-Validation samples: {X_cv_scaled.shape[0]}")
print(f"Test samples: {X_test_scaled.shape[0]}")
print("Data preparation complete and leakage-free!")

lambda_values = [0.0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]

best_lambda_nn = None
lowest_cv_loss_nn = float('inf')
best_weights = None  # We will store the exact weights here!

print(f"{'Lambda':<10} | {'Train Loss (MSE)':<18} | {'CV Loss (MSE)':<18}")
print("-" * 52)

for l_val in lambda_values:
    # Build model
    model = Sequential([
        Dense(16, activation='relu', kernel_regularizer=l2(l_val), input_shape=(X_train_scaled.shape[1],)),
        Dense(8, activation='relu', kernel_regularizer=l2(l_val)),
        Dense(1, activation='linear')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.003),
        loss='mean_squared_error',
        metrics=['mae']
    )

    history = model.fit(
        X_train_scaled, y_train,
        validation_data=(X_cv_scaled, y_cv),
        epochs=150,
        batch_size=32,
        verbose=0
    )

    final_train_loss = history.history['loss'][-1]
    final_cv_loss = history.history['val_loss'][-1]
    
    print(f"{l_val:<10.3f} | {final_train_loss:<18.4f} | {final_cv_loss:<18.4f}")

    # Check if this is our new champion
    if final_cv_loss < lowest_cv_loss_nn:
        lowest_cv_loss_nn = final_cv_loss
        best_lambda_nn = l_val
        #SAVE THE EXACT WEIGHTS OF THE WINNER RIGHT HERE
        best_weights = model.get_weights()

print("-" * 52)
print(f"winning Lambda: {best_lambda_nn} with CV Loss: {lowest_cv_loss_nn:.4f}")

# 2. Re-instantiate the final model structure and load the saved winning weights
final_model = Sequential([
    Dense(16, activation='relu', kernel_regularizer=l2(best_lambda_nn), input_shape=(X_train_scaled.shape[1],)),
    Dense(8, activation='relu', kernel_regularizer=l2(best_lambda_nn)),
    Dense(1, activation='linear')
])

final_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.003),
    loss='mean_squared_error',
    metrics=['mae']
)

# Apply the exact champion weights!
final_model.set_weights(best_weights)

print("winner model successfully reconstructed with its exact training state!")
# 6. Final Evaluation on the Untouched Test Set
test_predictions = final_model.predict(X_test_scaled).flatten()

test_mse = np.mean((test_predictions - y_test) ** 2)
test_mae = np.mean(np.abs(test_predictions - y_test))
test_rmse = np.sqrt(test_mse)

print("\nFinal Test Set Performance (Unbiased Evaluation):")
print(f"Test MAE : {test_mae:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")
