import numpy as np
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    return sigmoid(z) * (1 - sigmoid(z))

def mean_squared_error(y_true, y_pred):
    return np.sum((y_true - y_pred) ** 2  ) / len(y_true)

def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    mse_values = []
    initial_weights = initial_weights.reshape(-1,1)
    labels = labels.reshape(-1,1)
    for _ in range(epochs):
        # forward pass
        ws = features @ initial_weights + initial_bias # form weighted sum
        preds = sigmoid(ws) # get prediction/output from neuron
        error = mean_squared_error(labels, preds) # compute error
        mse_values.append(error) # record error for epoch
        # backprop errors to update weights and biases
        # from chain rule
        dLdw = features.T @  ((2/len(labels)) * (sigmoid(ws) - labels) * sigmoid_derivative(ws)).reshape(-1,1) 
        dLdb = np.dot(np.ones(features.shape[0]),  ((2/len(labels)) * (sigmoid(ws) - labels) * sigmoid_derivative(ws)))[0] # maintaining direct vector
        # gradient descent step
        initial_weights -= learning_rate * dLdw; initial_bias -= learning_rate * dLdb
    updated_weights, updated_bias = np.round(initial_weights, 4).flatten(), float(np.round(initial_bias, 4))
    return updated_weights, updated_bias, [round(float(mse), 4) for mse in mse_values]