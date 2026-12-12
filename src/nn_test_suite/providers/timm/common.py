from functools import partial
from typing import Any

import torch
from torch import Tensor, nn

from ..._case import Case, ExampleInputs, SubmoduleSpec


def _create_model(model_name: str, seed: int, *, reparameterized: bool) -> nn.Module:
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
        model = timm.create_model(model_name, pretrained=False, dtype=torch.float32).eval()
        if reparameterized:
            with torch.no_grad():
                model = timm.utils.reparameterize_model(model, inplace=True)

    return model.eval()


def _example_input(shape: tuple[int, ...], seed: int) -> Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32)


def build_model_case(
    case_id: str, registered_name: str, block_paths: tuple[str, ...], seed: int
) -> Case:
    model_name = registered_name.removesuffix("@reparameterized")
    model = _create_model(model_name, seed, reparameterized=model_name != registered_name)
    from timm.data import resolve_model_data_config

    input_size = resolve_model_data_config(model)["input_size"]
    image = _example_input((1, *input_size), seed)
    submodule = SubmoduleSpec(block_paths, partial(_sample_block_inputs, seed))
    return Case(case_id, model, (image,), {}, _submodule=submodule)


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
