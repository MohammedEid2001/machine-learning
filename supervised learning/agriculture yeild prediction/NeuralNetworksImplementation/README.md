# Corn Yield Prediction: From TensorFlow to a Custom NumPy Neural Network

## Overview
This project explores agricultural machine learning through two lenses:
1. **Library based exploration (TensorFlow/Keras):** Focused on chronological data splitting, diagnosing bias and variance, hyperparameter tuning ($\lambda$), and preventing data leakage on historical weather and corn yield data to compare fully against other library based algorithms (the XGBoost and LinearRegression implementations on other parts of the project).
2. **From scratch implementation (NumPy):** Built entirely from the ground up without deep learning libraries to gain a deep mathematical intuition of how neural networks work under the hood (forward propagation, backpropagation, gradients, and parameter updates).

---

## Part 1: Custom Neural Network from Scratch (`NeuralNetworkScratch`)
To truly understand the mechanics of neural networks, a custom class was implemented in `neural_network_scratch.py` featuring:
* **Dynamic Layer Architecture:** Supports dynamic layer configurations ( input $\rightarrow$ hidden layers $\rightarrow$ output).
* **Activation Functions & Derivatives:** Implemented a custom forward passes and analytical derivatives for **ReLU** and **Linear** activations.
* **Smart Weight Initialization:** Uses **He initialization** for ReLU layers and **Xavier-style** scaling for linear output layers to control variance.
* **Forward Pass & Caching:** Stores intermediate pre-activations ($Z$) and activations ($A$) in a cache dictionary to prepare for gradient computation.
* **Manual Backpropagation:** Computes partial derivatives step by step from the output layer back to the input, calculating weight gradients ($dW$) and bias gradients ($db$).
* **Gradient Descent Optimization:** Updates network weights and biases iteratively using full-batch gradient descent.

---

## Part 2: Dataset & Leakage-Free Splitting
To handle time series agricultural and weather data properly without leaking future trends into the past, a strict chronological split was maintained across experiments:
* **Training Set:** Historical data up to 2010 (used to fit model weights $w$ and $b$).
* **Cross-Validation / Test Sets:** Used for evaluating generalization on unseen years.
* **Feature Scaling:** Z-score standardization (mean and standard deviation) computed strictly on the training set and applied downstream to prevent data leakage.

---

## Code Architecture
* `neural_network_scratch.py`: Contains the core `NeuralNetworkScratch` class, activation functions, loss computation (MSE), backpropagation logic, and training loop (`fit`).
* `testing_scratch_code.py`: Script that loads the corn yield dataset, applies feature standardization, initializes the custom scratch network (`[5, 8, 4, 1]`), trains it over 1,000 epochs, and evaluates training/testing performance.

---

## Key Learnings & Takeaways
* **Mechanics of Backpropagation:** Implementing chain rule derivative calculations manually clarified how error signals propagate backward through weight matrices.
* **Tabular Data Dynamics:** Building networks from scratch highlighted the importance of proper scaling and learning rate selection to avoid exploding or vanishing gradients.
* **Bridging Theory and Libraries:** Transitioning from custom NumPy code to TensorFlow/Keras provideed a deep appreciation for automated differentiation and optimized hardware execution.

---

## How to Run
To run the custom scratch implementation:
```bash
python testing_scratch_code.py

to run the library version
python main.py