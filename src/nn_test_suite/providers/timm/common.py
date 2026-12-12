from collections.abc import Callable
from functools import partial
from typing import Any

import torch
from torch import Tensor, nn

from ..._case import Case, CaseFactory

_IMAGE_SHAPE = (1, 3, 224, 224)

type Component = Callable[[nn.Module, Tensor], tuple[nn.Module, tuple[int, ...]]]


def _create_model(
    model_name: str, seed: int, *, reparameterized: bool, **model_kwargs: Any
) -> nn.Module:
    try:
        import timm
    except ModuleNotFoundError as error:
        if error.name != "timm":
            raise
        raise ImportError(
            "The timm provider requires the timm extra. "
            "Install it with `pip install 'nn-test-suite[timm]'`."
        ) from error

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = timm.create_model(
            model_name, pretrained=False, dtype=torch.float32, **model_kwargs
        ).eval()
        if reparameterized:
            with torch.no_grad():
                model = timm.utils.reparameterize_model(model, inplace=True)

    return model.eval()


def _example_input(shape: tuple[int, ...], seed: int) -> Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32)


def build_model_case(case_id: str, model_name: str, seed: int) -> Case:
    model = _create_model(model_name, seed, reparameterized=False)
    from timm.data import resolve_model_data_config

    input_size = resolve_model_data_config(model)["input_size"]
    image = _example_input((1, *input_size), seed)
    return Case(case_id, model, (image,), {})


class _InputShapeFound(Exception):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__(shape)
        self.shape = shape


def input_shape_at(model: nn.Module, path: str, image: Tensor) -> tuple[int, ...]:
    def capture_shape(_module: nn.Module, args: tuple[Tensor, ...]) -> None:
        raise _InputShapeFound(tuple(args[0].shape))

    handle = model.get_submodule(path).register_forward_pre_hook(capture_shape)
    try:
        with torch.no_grad():
            model(image)
    except _InputShapeFound as found:
        return found.shape
    finally:
        handle.remove()

    raise RuntimeError(f"The model forward did not reach {path!r}")


def case_factories(
    model_name: str,
    block_path: str,
    head: Component,
    *,
    reparameterized: bool = False,
    **model_kwargs: Any,
) -> dict[str, CaseFactory]:
    prefix = f"timm/{model_name}"
    if reparameterized:
        prefix += "@reparameterized"

    def block(model: nn.Module, image: Tensor) -> tuple[nn.Module, tuple[int, ...]]:
        return model.get_submodule(block_path), input_shape_at(model, block_path, image)

    def build(case_id: str, component: Component | None, seed: int) -> Case:
        model = _create_model(
            model_name, seed, reparameterized=reparameterized, **model_kwargs
        )
        image = _example_input(_IMAGE_SHAPE, seed)
        if component is None:
            return Case(case_id, model, (image,), {})

        module, input_shape = component(model, image)
        return Case(case_id, module.eval(), (_example_input(input_shape, seed),), {})

    block_id = f"{prefix}/block/{block_path}"
    head_id = f"{prefix}/head"
    model_id = f"{prefix}/model"
    return {
        block_id: partial(build, block_id, block),
        head_id: partial(build, head_id, head),
        model_id: partial(build, model_id, None),
    }
