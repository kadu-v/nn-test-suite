from typing import Any

import pytest
import torch
from torch import nn

from nn_test_suite import load_case
from nn_test_suite.providers.timm.catalog import MODEL_BLOCK_PATHS


def test_catalog_contains_only_registered_timm_models() -> None:
    import timm

    model_names = {name.removesuffix("@reparameterized") for name in MODEL_BLOCK_PATHS}
    assert model_names <= set(timm.list_models())


def test_regnet_representative_submodule_inputs() -> None:
    case = load_case("timm/regnety_016/model", seed=42)
    assert case.submodule_keys == ("s2.b1", "s2.b2")
    assert case.submodule_key == "s2.b1"
    block = case.module.get_submodule(case.submodule_key)

    args, kwargs = case.submodule_inputs()
    generator = torch.Generator(device="cpu").manual_seed(42)
    expected_input = torch.randn((1, 48, 56, 56), generator=generator)
    assert torch.equal(args[0], expected_input)

    with torch.no_grad():
        output = block(*args, **kwargs)
    assert output.shape == (1, 120, 28, 28)

    args[0].zero_()
    new_args, new_kwargs = case.submodule_inputs("s2.b1")
    assert torch.equal(new_args[0], expected_input)
    assert new_kwargs == kwargs

    identity_args, identity_kwargs = case.submodule_inputs("s2.b2")
    assert identity_args[0].shape == (1, 120, 28, 28)
    with torch.no_grad():
        identity_output = case.module.get_submodule("s2.b2")(*identity_args, **identity_kwargs)
    assert identity_output.shape == identity_args[0].shape

    with pytest.raises(KeyError) as error:
        case.submodule_inputs("s1.b1")
    assert error.value.args == ("s1.b1",)


def test_mobilenetv4_hybrid_registers_attention_and_convolution() -> None:
    case = load_case("timm/mobilenetv4_hybrid_medium/model")
    assert case.submodule_key == "blocks.2.4"
    assert "blocks.2.0" in case.submodule_keys
    assert type(case.module.get_submodule("blocks.2.4")).__name__ == "MobileAttention"
    assert type(case.module.get_submodule("blocks.2.0")).__name__ == "UniversalInvertedResidual"


def test_pvt_submodule_keeps_positional_size() -> None:
    case = load_case("timm/pvt_v2_b0/model")
    assert case.submodule_key == "stages.1.blocks.0"
    assert case.submodule_keys == ("stages.1.blocks.0", "stages.3.blocks.0")

    args, kwargs = case.submodule_inputs()
    assert args[0].shape == (1, 784, 64)
    assert args[1:] == ((28, 28),)
    assert kwargs == {}

    args, kwargs = case.submodule_inputs("stages.3.blocks.0")
    assert args[0].shape[:2] == (1, 49)
    assert args[1:] == ((7, 7),)
    assert kwargs == {}


def test_cait_class_attention_keeps_class_token_argument() -> None:
    case = load_case("timm/cait_xxs24_224/model")
    assert case.submodule_keys == ("blocks.0", "blocks_token_only.0")

    args, kwargs = case.submodule_inputs("blocks_token_only.0")
    assert tuple(arg.shape for arg in args) == ((1, 196, 192), (1, 1, 192))
    assert kwargs == {}


def test_eva_submodule_copies_rope_and_keeps_keyword_arguments() -> None:
    case = load_case("timm/eva02_tiny_patch14_224/model")
    assert case.submodule_key == "blocks.0"
    block = case.module.get_submodule(case.submodule_key)
    _, kwargs = case.submodule_inputs()
    observed_kwargs: dict[str, Any] = {}

    def capture(
        _module: nn.Module, _args: tuple[Any, ...], block_kwargs: dict[str, Any]
    ) -> None:
        observed_kwargs.update(block_kwargs)

    with torch.no_grad(), block.register_forward_pre_hook(capture, with_kwargs=True):
        case.module(*case.args, **case.kwargs)

    assert kwargs.keys() == observed_kwargs.keys()
    torch.testing.assert_close(kwargs, observed_kwargs)
    assert kwargs["rope"].data_ptr() != observed_kwargs["rope"].data_ptr()


def test_mobileone_reparameterization_preserves_outputs() -> None:
    original = load_case("timm/mobileone_s0/model")
    fused = load_case("timm/mobileone_s0@reparameterized/model")

    assert torch.equal(original.args[0], fused.args[0])
    with torch.no_grad():
        expected = original.module(*original.args, **original.kwargs)
        actual = fused.module(*fused.args, **fused.kwargs)

    roundoff_atol = 32 * torch.finfo(expected.dtype).eps * expected.abs().max().item()
    torch.testing.assert_close(actual, expected, rtol=0, atol=roundoff_atol)

    block_path = original.submodule_key
    assert block_path is not None
    assert block_path == fused.submodule_key
    original_block = original.module.get_submodule(block_path)
    fused_block = fused.module.get_submodule(block_path)
    assert original_block.reparam_conv is None
    assert isinstance(fused_block.reparam_conv, nn.Conv2d)

    args, kwargs = original.submodule_inputs(block_path)
    with torch.no_grad():
        torch.testing.assert_close(original_block(*args, **kwargs), fused_block(*args, **kwargs))
