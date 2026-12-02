import numpy as np
def backprop_chain(a0: float, y: float, w: list, b: list) -> dict:
    """
    Compute gradients of C = (a_L - y)^2 with respect to each weight and bias
    in a chain network where every layer has a single sigmoid neuron.

    Args:
        a0: input activation (scalar)
        y: target value (scalar)
        w: list of L weights
        b: list of L biases

    Returns:
        Dictionary with keys 'dW' and 'dB', each a list of L floats rounded to 6 places.
    """
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    forward_acts = [a0]
    for l, weight_l in enumerate(w):
        forward_acts.append(sigmoid(weight_l * forward_acts[-1] + b[l]))
    dW, dB = [], []
    delta = 2 * (forward_acts[-1] - y) * forward_acts[-1] * (1 - forward_acts[-1])
    for i in range(len(w), 0, -1):
        dW.append(round(float(delta * forward_acts[i - 1]), 6)), dB.append(round(float(delta), 6))
        if i > 1:
            delta *= w[i - 1] * forward_acts[i - 1] * (1 - forward_acts[i - 1])
    return {'dW' : dW[::-1], 'dB' : dB[::-1]}