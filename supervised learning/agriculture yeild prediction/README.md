# Corn Yield Prediction: An Iterative Machine Learning Journey

## Overview
This project is a comprehensive machine learning engineering study predicting county level corn yields (1994–2024) using weather and temporal data. Starting from supervised learning fundamentals, the project systematically evolves through three distinct modeling paradigms—**from-scratch Linear Regression**, **Deep Neural Networks (TensorFlow/Keras)**, and an engineered **Trend-Residual Hybrid Model (XGBoost + Linear)**—following professional workflows for chronological data splitting, leakage prevention, and hyperparameter diagnostics.

---

## Dataset & Feature Engineering
* **Target ($y$):** `yield_t_ha` (Corn yield in tonnes per hectare).
* **Feature Inputs:**
  * `year` (capturing technological and agronomic macro-trends)
  * Growing season precipitation & mean temperatures
  * July precipitation & averaged maximum temperatures
  * Polynomial and interaction terms (e.g., squared weather features and year-weather interactions).

---

## Data Splitting & Leakage Prevention
To prevent future data leakage across time series observations, a strict chronological split was enforced across all model phases:
1. **Training Set:** Historical data (up to 2003 / 2010 depending on experiment phase) used to fit weights and parameters.
2. **Cross-Validation (CV) Set:** Intermediate window used strictly for hyperparameter tuning (e.g., L2 regularization $\lambda$, model depth).
3. **Test Set:** Future window (2008+ / 2018+) locked away for a single, unbiased evaluation.
* **Leakage-Free Scaling:** Z-score standardization (mean and standard deviation) was computed **strictly on the training set** and applied downstream.

---

## Project Evolution & Architectural Phases

### Phase 1: Linear Regression & Ridge Regularization (Course 1 Foundations)
* **Implementation:** Built linear regression completely from scratch (vectorized forward pass, gradient computation, gradient descent, and L2 regularization) alongside a parallel scikit learn Ridge implementation.
* **Tuning:** Selected optimal regularization strength ($\lambda = 13$) via validation MAE.
* **Insight:** Established robust baseline metrics and mastered the mechanics of weight updates, feature scaling, and bias preservation.

### Phase 2: Deep Neural Networks (TensorFlow / Keras)
* **Architecture:** Transitioned to a Multi-Layer Perceptron (`16 -> 8 -> 1` structure with ReLU activations) to capture non-linear weather interactions.
* **Hyperparameter Tuning:** Conducted a sweep over L2 regularization ($\lambda$) to combat high variance (overfitting).
* **Engineering Rigor:** Implemented a programmatic weight locking mechanism (`model.get_weights()`) the millisecond lowest CV loss was achieved, ensuring complete reproducibility despite random weight initializations.

### Phase 3: XGBoost & The Trend-Residual Hybrid Architecture
* **The Tree Extrapolation Problem:** Discovered that raw tree based models (XGBoost) fail catastrophically on chronological splits (Test RMSE > 2.0) because **decision trees cannot extrapolate** past the maximum values (e.g., years) seen during training.
* **The Hybrid Solution:** Engineered a custom **Trend-Residual Hybrid Model**:
  1. *Macro-Trend:* A Linear Regression model captures the steady upward technological trend using the `year`.
  2. *Weather Residuals:* An `XGBRegressor` is trained exclusively to predict the de-trended residuals driven by localized weather anomalies.
  3. *Reassembly:* Final Prediction = $\text{Linear Trend}(year) + \text{XGBoost Residuals}(\text{Weather})$.

---

## Comprehensive Results Summary

| Model Paradigm | Test MAE (Tonnes/Ha) | Test RMSE (Tonnes/Ha) | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Training Mean Baseline** | 2.6770 | 2.9850 | Absolute naive baseline. |
| **Linear Regression / Ridge** | 1.5900 | 1.9970 | Good linear baseline, but misses non-linear extremes. |
| **Raw XGBoost (Tree Ensemble)** | 1.7900 | 2.0659 | Fails due to tree extrapolation blind spots on chronological splits. |
| **Trend-Residual Hybrid (Linear + XGB)**| 1.0967 | 1.3560 | **Massive success:** Decouples macro-trends from weather variance. |
| **Tuned Neural Network (DNN)** | **0.9942** | **1.2100** | **Best Performer:** Smooth continuous weights handle temporal trends and non-linearities natively. |

---

## Key Learnings & Takeaways
* **Algorithmic Suitability:** the tree based models (XGBoost) dominate random splits but struggle with time-series/chronological extrapolation unless de-trended.
* **Continuous vs. Discontinuous Projections:** Neural networks and linear models excel at projecting upward trends into the future because they rely on continuous mathematical weights.
* **Engineering Hygiene:** Chronological splitting, leakage-free scaling, and reproducible weight-saving loops are mandatory for honest machine learning evaluation.

---

## How to Run
```bash
pip install -r requirements.txt
python neural_net_model.py
python xg_boost_hybrid_model.py