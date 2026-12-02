import numpy as np
def sigmoid_activation(z):
    """
    Applies sigmoid activation to a given input, returns the result.
    """
    return 1 / (1 + np.exp(-z))

def digit_network_forward(image, weights, biases):
    """Run an image through a fully connected sigmoid network.

    Returns (output activations rounded to 4 decimals, predicted digit).
    """
    activ = np.array(image).reshape(-1)
    for i, weight in enumerate(weights):
        weighted_sum = np.array(weight) @ activ
        activ = sigmoid_activation(weighted_sum + np.array(biases[i]))
    return np.round(activ, decimals = 4).tolist(), int(np.argmax(activ))