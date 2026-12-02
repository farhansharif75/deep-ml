import numpy as np
def sgd_update(X: np.ndarray, y: np.ndarray, weights: np.ndarray, learning_rate: float, n_iter: int) -> list:
    """
    Perform n_iter steps of stochastic gradient descent on a linear regression
    model with MSE loss, cycling through samples in order.

    Returns the final weight vector as a Python list.
    """
    for i in range(min(n_iter, len(X))):
        X_choice = X[i]
        y_pred = np.dot(X_choice, weights)
        grad_mse = 2 * X[i] * (y_pred - y[i])
        weights -= learning_rate * grad_mse
    return weights