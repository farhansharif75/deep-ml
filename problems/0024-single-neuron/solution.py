import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    weighted_sum = np.array(features) @ np.array(weights)
    prob = 1 / (1 + np.exp(-(weighted_sum + bias)))
    mse = (1 / len(labels)) * np.sum((np.array(labels) - prob) ** 2)
    return prob, mse