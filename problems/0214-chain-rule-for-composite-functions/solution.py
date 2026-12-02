import numpy as np
def compute_chain_rule_gradient(functions: list[str], x: float) -> float:
    """
    Compute derivative of composite functions using chain rule.
    
    Args:
        functions: List of function names (applied right to left)
                  Available: 'square', 'sin', 'exp', 'log'
        x: Point at which to evaluate derivative
    
    Returns:
        Derivative value at x
    
    Example:
        ['sin', 'square'] represents sin(x²)
        ['exp', 'sin', 'square'] represents exp(sin(x²))
    """
    assert set(functions).issubset({'square', 'sin', 'exp', 'log'}), "Input list 'functions' must contain only the following: 'square', 'sin', 'exp', 'log'"
    func_map = {
        'square': lambda x : x ** 2,
        'sin' : lambda x: np.sin(x),
        'exp' : lambda x: np.exp(x),
        'log' : lambda x: np.log(x)
        }
    derv_map = {
        'square': lambda x : 2 * x,
        'sin' : lambda x: np.cos(x),
        'exp' : lambda x: np.exp(x),
        'log' : lambda x: 1 / x
        }
    value = x
    grad = 1.0
    for function in reversed(functions):
        grad *= derv_map[function](value)
        value = func_map[function](value)
    return grad