from torch import Tensor, nn

from .common import input_shape_at


def head(model: nn.Module, image: Tensor) -> tuple[nn.Module, tuple[int, ...]]:
    shape = input_shape_at(model, "global_pool", image)
    return nn.Sequential(model.global_pool, model.fc), shape
