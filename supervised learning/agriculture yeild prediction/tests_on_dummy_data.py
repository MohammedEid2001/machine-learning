import numpy as np

from LinearRegressionFromScratch import LinearRegressionScratch


X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5]
])

#y = 2X + 1
y = np.array([
    3,
    5,
    7,
    9,
    11
])


model = LinearRegressionScratch(
    learning_rate=0.01,
    n_iterations=2000
)

model.fit(X, y)

print("Weights:", model.weights_)
print("Bias:", model.bias_)

print("Predictions:")
print(model.predict([[6], [7]]))
print(model.cost_history_[0])
print(model.cost_history_[-1])