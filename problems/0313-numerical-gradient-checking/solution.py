import numpy as np

def numerical_gradient_check(f, x, analytical_grad, epsilon=1e-7):
    """
    Perform numerical gradient checking using centered finite differences.
    
    Args:
        f: A function that takes a numpy array and returns a scalar
        x: numpy array, the point at which to check gradient
        analytical_grad: numpy array, the analytically computed gradient
        epsilon: float, small value for finite difference approximation
    
    Returns:
        tuple: (numerical_grad, relative_error)
    """
    numerical_grad = []
    for i, x_i in enumerate(x):
        x[i] += epsilon
        forward_diff = f(x)
        x[i] -= 2 * epsilon
        backward_diff = f(x)
        cfd = (forward_diff- backward_diff) / (2 * epsilon)
        numerical_grad.append(cfd)
        x[i] += epsilon
    numerical_grad, elementwise_error = np.array(numerical_grad), numerical_grad - analytical_grad
    relative_error = np.linalg.norm(elementwise_error) / (np.linalg.norm(numerical_grad) + np.linalg.norm(analytical_grad))
    return numerical_grad, relative_error