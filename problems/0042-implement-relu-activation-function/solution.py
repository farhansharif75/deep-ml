import numpy as np
def relu(z: float) -> float:
    return np.where(z > 0, z, 0)
