from collections.abc import Callable
from functools import partial
from typing import Any

import torch
from torch import Tensor, nn

from ..._case import Case, CaseFactory, ExampleInputs, SubmoduleSpec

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


def build_model_case(
    case_id: str, model_name: str, block_paths: tuple[str, ...], seed: int
) -> Case:
    model = _create_model(model_name, seed, reparameterized=False)
    from timm.data import resolve_model_data_config

    input_size = resolve_model_data_config(model)["input_size"]
    image = _example_input((1, *input_size), seed)
    return _whole_model_case(case_id, model, image, block_paths, seed)


class _InputsCaptured(Exception):
    def __init__(self, inputs: ExampleInputs) -> None:
        super().__init__()
        self.inputs = inputs


def _capture_inputs(
    model: nn.Module, path: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> ExampleInputs:
    def capture(
        _module: nn.Module, block_args: tuple[Any, ...], block_kwargs: dict[str, Any]
    ) -> None:
        raise _InputsCaptured((block_args, block_kwargs))

    block = model.get_submodule(path)
    try:
        with torch.no_grad(), block.register_forward_pre_hook(capture, with_kwargs=True):
            model(*args, **kwargs)
    except _InputsCaptured as captured:
        return captured.inputs

    raise RuntimeError(f"The model forward did not reach {path!r}")


def input_shape_at(model: nn.Module, path: str, image: Tensor) -> tuple[int, ...]:
    args, _ = _capture_inputs(model, path, (image,), {})
    return tuple(args[0].shape)


def _copy_tensor(value: Any) -> Any:
    return value.detach().clone() if isinstance(value, Tensor) else value


def _sample_block_inputs(
    seed: int, path: str, model: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> ExampleInputs:
    block_args, block_kwargs = _capture_inputs(model, path, args, kwargs)
    if not block_args or not isinstance(block_args[0], Tensor):
        raise RuntimeError(f"Submodule {path!r} did not receive a tensor as its first argument")

    activation = _example_input(tuple(block_args[0].shape), seed)
    return (
        (activation, *map(_copy_tensor, block_args[1:])),
        {key: _copy_tensor(value) for key, value in block_kwargs.items()},
    )


def _whole_model_case(
    case_id: str, model: nn.Module, image: Tensor, block_paths: tuple[str, ...], seed: int
) -> Case:
    submodule = SubmoduleSpec(block_paths, partial(_sample_block_inputs, seed))
    return Case(case_id, model, (image,), {}, _submodule=submodule)


def case_factories(
    model_name: str,
    block_paths: tuple[str, ...],
    head: Component,
    *,
    reparameterized: bool = False,
    **model_kwargs: Any,
) -> dict[str, CaseFactory]:
    prefix = f"timm/{model_name}"
    if reparameterized:
        prefix += "@reparameterized"
    block_path = block_paths[0]

    def block(model: nn.Module, image: Tensor) -> tuple[nn.Module, tuple[int, ...]]:
        return model.get_submodule(block_path), input_shape_at(model, block_path, image)

    def build(case_id: str, component: Component | None, seed: int) -> Case:
        model = _create_model(
            model_name, seed, reparameterized=reparameterized, **model_kwargs
        )
        image = _example_input(_IMAGE_SHAPE, seed)
        if component is None:
            return _whole_model_case(case_id, model, image, block_paths, seed)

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
