import torch
from torch import Tensor, nn


class ViTHead(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.fc_norm = model.fc_norm
        self.head_drop = model.head_drop
        self.head = model.head

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc_norm(x[:, 0])
        return self.head(self.head_drop(x))


def head(model: nn.Module, image: Tensor) -> tuple[nn.Module, tuple[int, ...]]:
    with torch.no_grad():
        shape = tuple(model.forward_features(image).shape)
    return ViTHead(model), shape
