import numpy as np
class LinearRegressionScratch:
    def __init__ (self, learning_rate= 0.01, n_iterations=10000, lambda_ = 0.0):
        self.learning_rate= learning_rate
        self.n_iterations= n_iterations
        self.weights_ = None
        self.bias_ = None
        self.lambda_ = lambda_
        self.cost_history_ = []
    def _initialize_parameters(self, n_features):
        self.weights_ = np.zeros(n_features)
        self.bias_ = 0.0
    def _predict(self,X):
        return X @ self.weights_ + self.bias_
    def _compute_cost(self, y, predictions):
        m = len(y)
        mse_cost = (1/(2*m))*np.sum((predictions-y)**2)
        regularization_cost = self.lambda_/(2*m)*np.sum(self.weights_**2)
        return mse_cost + regularization_cost
    def _compute_gradient(self, X,y, predictions):
        errors = predictions - y
        m = len(y)
        dj_dw = (1/m) * (X.T @ errors)
        dj_dw += self.lambda_/m * self.weights_
        dj_db = (1/m) * np.sum(errors)
        return dj_dw , dj_db
    def fit(self, X , y):
        X = np.asarray(X, dtype = float)
        y = np.asarray(y,dtype = float)
        n_features= X.shape[1]
        self._initialize_parameters(n_features)
        self.cost_history_ =[]
        for _ in range(self.n_iterations):
            predictions = self._predict(X)
            cost = self._compute_cost(y,predictions)
            dw,db = self._compute_gradient(X,y,predictions)
            self.weights_ -= self.learning_rate*dw
            self.bias_ -= self.learning_rate * db
            self.cost_history_.append(cost)
        return self
    def predict(self,X):
        X = np.asarray(X,dtype= float)
        return self._predict(X)