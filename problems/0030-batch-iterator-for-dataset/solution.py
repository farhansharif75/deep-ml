import numpy as np
def batch_iterator(X, y=None, batch_size=64):
    X_batches = [X[i : i + batch_size].tolist() for i in range(0, len(X), batch_size)]
    if y is not None:
        y_batches = [y[i : i + batch_size].tolist() for i in range(0, len(X), batch_size)]
        return [[batchX, batchy] for batchX, batchy in zip(X_batches, y_batches)]
    return X_batches