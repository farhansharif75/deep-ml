import numpy as np
def dense_backward(a_prev: np.ndarray, W: np.ndarray, b: np.ndarray, y: np.ndarray) -> dict:
    """
    Compute gradients of the squared-error cost w.r.t. W, b, and a_prev
    for a dense layer z = W @ a_prev + b followed by sigmoid activation.

    Args:
        a_prev: activations from previous layer, shape (K,)
        W: weight matrix, shape (J, K)
        b: bias vector, shape (J,)
        y: target vector, shape (J,)

    Returns:
        dict with keys 'dW' (J x K nested list), 'db' (list of length J),
        and 'da_prev' (list of length K).
    """
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    forward_act = sigmoid(W @ a_prev + b)
    delta = 2 * (forward_act - y) * forward_act * (1 - forward_act)
    return {'dW' : np.outer(delta, a_prev), 'db' : delta, 'da_prev' : W.T @ delta}