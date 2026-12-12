from torch import Tensor, nn

from .common import input_shape_at


def head(model: nn.Module, image: Tensor) -> tuple[nn.Module, tuple[int, ...]]:
    shape = input_shape_at(model, "final_conv", image)
    return nn.Sequential(model.final_conv, model.head), shape
