import numpy as np
def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    assert method in ('batch', 'stochastic', 'mini_batch')
    if method == 'batch':
        for epoch in range(n_epochs):
            y_pred = X @ weights
            grad_mse = (2 / len(X)) * X.T @ (y_pred - y)
            weights -= learning_rate * grad_mse
        return weights

    elif method == 'stochastic':
        for epoch in range(n_epochs):
            for i in range(len(X)):
                X_choice, y_choice = X[i], y[i]
                y_pred = np.dot(X_choice, weights)
                grad_mse = 2 * X_choice * (y_pred - y_choice)
                weights -= learning_rate * grad_mse
        return weights

    elif method == 'mini_batch':
        for epoch in range(n_epochs):
            for i in range(0, len(X), batch_size):
                X_batch, y_batch = X[i : i + batch_size], y[i : i + batch_size]
                y_pred = np.dot(X_batch, weights)
                grad_mse = (2 / len(X_batch)) * X_batch.T @ (y_pred - y_batch)
                weights -= learning_rate * grad_mse
        return weights