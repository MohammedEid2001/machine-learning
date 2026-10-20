import numpy as np


#ACTIVATION FUNCTIONS
def relu(Z):
    return np.maximum(0, Z)

def linear(Z):
    return Z
#ACTIVATION DERIVATIVES
def relu_derivative(Z):
    return (Z > 0).astype(float)

def linear_derivative(Z):
    return np.ones_like(Z)

ACTIVATIONS = {
    "relu": {
        "forward": relu,
        "derivative": relu_derivative
    },
    "linear": {
        "forward": linear,
        "derivative": linear_derivative
    }
}

#the class implementation
class NeuralNetworkScratch:

    def __init__(
        self,
        layer_sizes,
        activations,
        learning_rate=0.01,
        seed=None
    ):

        # Validate architecture
        if len(layer_sizes) < 2:
            raise ValueError(
                "The network must have at least an input and output layer."
            )

        if any(
            not isinstance(size, (int, np.integer))
            or isinstance(size, (bool, np.bool_))
            or size <= 0
            for size in layer_sizes
        ):
            raise ValueError(
                "Every layer size must be a positive integer."
            )

        if len(activations) != len(layer_sizes) - 1:
            raise ValueError(
                "Provide exactly one activation per trainable layer."
            )

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        for name in activations:
            if name not in ACTIVATIONS:
                raise ValueError(
                    f"Unsupported activation: {name}. "
                    f"Choose from {list(ACTIVATIONS)}."
                )

        self.layer_sizes = list(layer_sizes)
        self.activation_names = list(activations)
        self.learning_rate = learning_rate

        self.number_of_layers = len(layer_sizes) - 1

        # Random number generator
        self.rng = np.random.default_rng(seed)

        # Initialize parameters
        self.weights = []
        self.biases = []

        for layer in range(self.number_of_layers):

            fan_in = layer_sizes[layer]
            fan_out = layer_sizes[layer + 1]

            activation_name = activations[layer]

            # He initialization for ReLU.
            # xavier style initialization for linear layers.
            if activation_name == "relu":
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(1.0 / fan_in)

            W = self.rng.standard_normal(
                (fan_out, fan_in)
            ) * scale

            b = np.zeros((fan_out, 1))

            self.weights.append(W)
            self.biases.append(b)

    #FORWARD PROPAGATION
    def forward(self, X):

        X = np.asarray(X, dtype=float)

        # Internally, examples are columns.
        if X.ndim != 2:
            raise ValueError(
                "X must be a 2D array with shape "
                "(number_of_features, number_of_examples)."
            )

        if X.shape[0] != self.layer_sizes[0]:
            raise ValueError(
                f"Expected {self.layer_sizes[0]} input features, "
                f"but received {X.shape[0]}."
            )

        if X.shape[1] == 0:
            raise ValueError("X must contain at least one example.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        #input activations
        A = X
        #storing intermediate values for backpropagation
        cache = {
            "A": [X],
            "Z": []
        }

        # Process every layer dynamically
        for layer in range(self.number_of_layers):

            W = self.weights[layer]
            b = self.biases[layer]

            activation_name = self.activation_names[layer]

            # Weighted sum
            Z = W @ A + b

            #applying the activation
            activation_function = ACTIVATIONS[
                activation_name
            ]["forward"]

            A = activation_function(Z)

            #caching intermediate values
            cache["Z"].append(Z)
            cache["A"].append(A)

        return A, cache

    #PREDICTIONS
    def predict(self, X):

        predictions, _ = self.forward(X)

        return predictions

    def compute_loss(self, y_pred, y_true):
        """
            Calculates mean squared error.
        """
        if y_pred.shape != y_true.shape:
                raise ValueError(
                    f"Prediction shape {y_pred.shape} does not match "
                    f"target shape {y_true.shape}."
                )
        
        if y_true.size == 0:
                raise ValueError("Targets cannot be empty.")
        
        if not np.all(np.isfinite(y_pred)):
                raise ValueError("Predictions contain NaN or infinite values.")
        
        if not np.all(np.isfinite(y_true)):
                raise ValueError("Targets contain NaN or infinite values.")
        
        loss = np.mean((y_pred - y_true) ** 2)
        
        return float(loss)

    def backward(self, y_true, cache):
         """
             Calculates gradients for every layer using backpropagation.
             """
         activations = cache["A"]
         pre_activations = cache["Z"]
         y_pred = activations[-1]

         if y_pred.shape != y_true.shape:
             raise ValueError(
                 f"Prediction shape {y_pred.shape} does not match "
                 f"target shape {y_true.shape}."
             )

         if not np.all(np.isfinite(y_true)):
             raise ValueError("Targets contain NaN or infinite values.")

         # Derivative of mean squared error with respect to predictions.
         dA = 2.0 * (y_pred - y_true) / y_true.size
         gradients = [None] * len(self.weights)

         # Traversing the network from the output layer to the first layer.
         for layer in reversed(range(len(self.weights))):

             # Values from the forward pass.
             A_prev = activations[layer]
             Z = pre_activations[layer]

             # Derivative of this layer's activation function.
             activation_name = self.activation_names[layer]
             activation_derivative = ACTIVATIONS[activation_name]["derivative"]

             # Gradient with respect to the pre-activation values.
             dZ = dA * activation_derivative(Z)

             # Gradients for this layer's parameters.
             dW = dZ @ A_prev.T
             db = np.sum(dZ, axis=1, keepdims=True)

             gradients[layer] = {
                 "dW": dW,
                 "db": db
             }

             # Passing the gradient to the preceding layer.
             dA = self.weights[layer].T @ dZ

         return gradients

    def update_parameters(self, gradients):
        """
        Updates all weights and biases using gradient descent.
        """
        for layer in range(len(self.weights)):
            self.weights[layer] -= (
                self.learning_rate * gradients[layer]["dW"]
            )

            self.biases[layer] -= (
                self.learning_rate * gradients[layer]["db"]
            )

    def fit(self, X, y, epochs=200, verbose=True, print_every=10):
        """
        Trains the neural network using full batch gradient descent.
        """
        if epochs < 1:
            raise ValueError("epochs must be at least 1.")

        if print_every < 1:
            raise ValueError("print_every must be at least 1.")

        if X.ndim != 2 or y.ndim != 2:
            raise ValueError("X and y must both be 2D arrays.")

        if X.shape[1] != y.shape[1]:
            raise ValueError(
                "X and y must contain the same number of examples."
            )

        if X.shape[1] == 0:
            raise ValueError("Training data cannot be empty.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("Training data contains NaN or infinite values.")

        if X.shape[0] != self.layer_sizes[0]:
            raise ValueError(
                f"Expected {self.layer_sizes[0]} input features, "
                f"but received {X.shape[0]}."
            )

        if y.shape[0] != self.layer_sizes[-1]:
            raise ValueError(
                f"Expected {self.layer_sizes[-1]} output values per example, "
                f"but received {y.shape[0]}."
            )

        history = []

        for epoch in range(1, epochs + 1):

            # Forward propagation.
            y_pred, cache = self.forward(X)

            # Calculate the current loss.
            loss = self.compute_loss(y_pred, y)

            # Backpropagation.
            gradients = self.backward(y, cache)

            # Update the parameters.
            self.update_parameters(gradients)

            # Record the loss from this iteration's forward pass.
            history.append(loss)

            if verbose and (
                epoch == 1
                or epoch % print_every == 0
                or epoch == epochs
            ):
                print(f"Epoch {epoch:5d}/{epochs} | Loss: {loss:.6f}")

        return history