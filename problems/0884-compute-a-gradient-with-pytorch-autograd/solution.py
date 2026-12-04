import torch
def grad_of_quadratic(x_value: float) -> float:
    x = torch.Tensor([x_value]).double(); x.requires_grad = True
    fx = x ** 2 + 3 * x + 2
    fx.backward()
    return x.grad.item()