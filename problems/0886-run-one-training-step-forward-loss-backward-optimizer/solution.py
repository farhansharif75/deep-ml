import torch
import torch.nn as nn
import torch.nn.functional as F

def train_one_step(model: nn.Module, x: torch.Tensor, y: torch.Tensor, lr: float) -> float:
    optimizer, loss_fn = torch.optim.SGD(model.parameters(), lr = lr), nn.MSELoss()
    optimizer.zero_grad()
    preds = model(x); loss = loss_fn(preds, y)
    loss.backward()
    optimizer.step()
    return loss.item()