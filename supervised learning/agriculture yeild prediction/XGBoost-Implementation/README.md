# Part3:The XGBoost Experiment & Trend Residual Hybrid Architecture

## Overview
Following the optimization of our Neural Network baseline, i wanted to  evaluate **XGBoost** on same project and data,which is a widely acclaimed gradient boosted decision tree algorithm. This phase of the project tested raw tree performance on chronological agricultural splits, diagnosed fundamental algorithmic limitations regarding time series extrapolation, and engineered a **Trend-Residual Hybrid Model** to unlock superior predictive stability.

---

## 1. The Raw XGBoost Trial & Failure Analysis

### The Initial Performance Shock
When trained directly on the raw dataset (including the `year` feature or weather features alone), default and tuned XGBoost implementations delivered poor generalization results on the future test set:
* **Raw XGBoost with `year`:** Test MAE soared to **1.7900** / Test RMSE to **2.0659**.
* **Raw XGBoost without `year`:** Test MAE blew out to **3.2250** / Test RMSE to **3.4636**.

### Why XGBoost Failed (Tree Extrapolation Blind Spot)
This performance dip exposed to me a critical architectural limitation of decision-tree ensembles: **trees cannot extrapolate.** 
* Tree models operate by sorting inputs into rigid, rectangular bins derived strictly from the bounds of the training data. 
* When faced with a chronological split (training on data up to 2010, predicting 2018+), trees fail to project upward macro-trends (like technological advancements in farming over time) because they cannot output values outside the historical training range. Stripping the `year` feature blinded the model entirely to long term baseline shifts.

---

## 2. Engineering the Trend-Residual Hybrid Model

To fix tree blindness without abandoning XGBoost's pattern matching strengths, i decoupled the forecasting task into a two-stage pipeline:

1. **Macro-Trend Modeling (Linear Regression):** 
   A simple linear regression model was trained strictly on the `year` feature to capture the overarching upward technological growth trajectory of corn yields over time (slope learned: historical baseline increases).
2. **De-Trending & Residual Learning (XGBoost):** 
   The linear trend predictions were subtracted from the actual training targets to isolate the **residuals** (the localized variance caused by yearly weather fluctuations like July temperature and precipitation). An `XGBRegressor` was then trained exclusively to predict these weather-driven residuals.
3. **Reassembly:** 
   Final predictions were synthesized dynamically by adding the linear trend projection back to the XGBoost residual forecast:
   $$\text{Final Prediction} = \text{Linear Trend}(year) + \text{XGBoost Residuals}(\text{Weather})$$

---

## 3. Final Model Performance Comparison

By isolating the time trend from weather volatility, the hybrid model drastically improved stability over raw tree implementations and standard linear regression baselines.

| Model Architecture | Test MAE (Tonnes/Ha) | Test RMSE (Tonnes/Ha) | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Pure Linear Regression Baseline** | ~1.6900 | — | Fails to capture non-linear weather extremes. |
| **Raw XGBoost (Default/Tuned)** | 1.7900 | 2.0659 | Fails completely due to inability to extrapolate forward chronological years. |
| **Tuned Neural Network (DNN)** | **0.9942** | **1.2100** | Uses continuous weights; natively handles temporal projection and smooth non linearities. |
| **Trend-Residual Hybrid (Linear + XGBoost)** | **1.0967** | **1.3560** | **massive recovery:** Successfully bridges tree limitations by separating macro-trends from weather residuals. |

---

## 4. Key Engineering Takeaways

* **No Universal Silver Bullet:** Algorithms praised for tabular data (like XGBoost) can fail drastically on chronological or time-series splits if data boundaries shift.
* **De-Coupling Complexity:** De-trending time-series targets allows non robust estimators (like decision trees) to focus purely on localized features (weather anomalies) rather than forcing them to extrapolate macro-trends.
* **The Value of Iterative Diagnostics:** Building multiple model paradigms (Linear $\rightarrow$ Neural Network $\rightarrow$ Tree Ensemble $\rightarrow$ Hybrid) provided me a deep structural insight into why models succeed or fail under rigorous engineering constraints, which is a valuable insight i learned from this project phases , starting from a simple linear regression model that ive built from scratch for this problem,  to neural networks, and finally this part of the project.