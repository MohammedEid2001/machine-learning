# Corn Yield Prediction using a Multi-Layer Neural Network (TensorFlow/Keras)

## Overview
This project builds upon the previous agricultural machine learning work, transitioning from a basic linear regression model to a Multi-Layer Neural Network implemented using TensorFlow and Keras. Following Andrew Ng’s  machine learning development Course 2, this project focuses heavily on data splitting, diagnosing bias and variance, hyperparameter tuning, and preventing data leakage.

---

## Dataset and Leakage-Free Splitting
To handle time-series agricultural and weather data properly without leaking future trends into the past, a strict 3-way(60/20/20) split was implemented:
* Training Set: Historical data up to 2010 (used to fit model weights $w$ and $b$).
* Cross-Validation (CV) Set: Years 2011–2017 (used for architecture decisions and hyperparameter tuning).
* Test Set: Years 2018–2024 (locked away for a single, final unbiased evaluation).

Feature Scaling: Z-score standardization (mean and standard deviation) was computed strictly on the training set and applied to the CV and test sets to prevent data leakage.

---

## The Iterative Development Journey & Troubleshooting

### 1. Diagnosing High Variance (Overfitting)
an initial deeper network architecture (25 $\rightarrow$ 15 units) produced very low training loss, but a massive cross validation loss ($J_{cv} \gg J_{train}$).Which was a case of high variance (overfitting) indicated that the network was memorizing training noise rather than learning generalizable weather patterns.

### 2. Architectural Refinement & Regularization Sweep ($\lambda$)
* Architecture: i simplified the network layers down to a 16 -> 8 structure to restrict its capacity to overfit on tabular agricultural data.
* Regularization Sweep: i executed a comprehensive for loop testing multiple L2 regularization ($\lambda$) values. 
* Reproducibility and Weight Locking: To solve the challenge of random weight re-initialization causing unstable variations across runs, i implemented a custom seed for reproducebility between the runs , as well as a checkpoint method using model.get_weights() to instantly capture and lock in the exact best weights the millisecond lowest CV loss was achieved.

---

## Final Model Results & Linear Regression Comparison

* Neural Network Test Performance:
  * Test MAE: 0.9942 tonnes/hectare
  * Test RMSE: 1.2100 tonnes/hectare

* Updated Data Split Experiment (Linear / Ridge Model):
  When adjusting the temporal splits in the first linear regression code(to test with common ground for both neural network and linear regression methods) to Train (up to 2010), CV (2011–2017), and Test (2018 and above), the linear-based pipeline achieved a Test MAE of 1.367 and a Test RMSE of 1.69, showing strong predictive stability across different historical validation windows, and slightly worse results that what achieved from the neural network approach .

---

## Key Learnings & Takeaways
* Tabular Data Dynamics: Deep neural networks on small tabular datasets require careful architecture downsizing and regularization to prevent catastrophic high variance.
* Hyperparameter Tuning Workflow: Tuning $\lambda$ via a validation loop is critical for finding the sweet spot between underfitting and overfitting.
* Reproducibility Control: Saving model weights programmatically in loops ensures that hyperparameter search results can be deterministically verified and deployed.

---

## How to Run
`bash
pip install -r requirements.txt
python neural_net_model.py