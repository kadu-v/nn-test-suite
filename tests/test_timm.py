from contextlib import ExitStack
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from nn_test_suite import load_case
from nn_test_suite.providers.timm.catalog import MODEL_BLOCK_PATHS


def test_catalog_contains_only_registered_timm_models() -> None:
    import timm

    assert MODEL_BLOCK_PATHS.keys() <= set(timm.list_models())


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


@pytest.mark.parametrize(
    ("model_name", "block_path", "head_paths", "head_uses_output"),
    [
        ("mobileone_s0", "stages.1.0", ("final_conv", "head"), False),
        ("mobileone_s0@reparameterized", "stages.1.0", ("final_conv", "head"), False),
        ("resnet18", "layer2.0", ("global_pool", "fc"), False),
        ("vit_tiny_patch16_224", "blocks.0", ("fc_norm", "head_drop", "head"), True),
    ],
)
def test_components_match_the_parent_model(
    model_name: str, block_path: str, head_paths: tuple[str, ...], head_uses_output: bool
) -> None:
    prefix = f"timm/{model_name}"
    full = load_case(f"{prefix}/model")
    block = load_case(f"{prefix}/block/{block_path}")
    head = load_case(f"{prefix}/head")

    parent_block = full.module.get_submodule(block_path)
    head_boundary = "norm" if head_uses_output else head_paths[0]
    head_tap = full.module.get_submodule(head_boundary)
    activations: dict[str, Tensor] = {}

    def save_block_input(_module: nn.Module, args: tuple[Tensor, ...]) -> None:
        activations["block_input"] = args[0].clone()

    def save_block_output(
        _module: nn.Module, _args: tuple[Tensor, ...], output: Tensor
    ) -> None:
        activations["block_output"] = output.clone()

    def save_head_input(
        _module: nn.Module, args: tuple[Tensor, ...], output: Tensor
    ) -> None:
        activations["head_input"] = (output if head_uses_output else args[0]).clone()

    with ExitStack() as stack, torch.no_grad():
        stack.enter_context(parent_block.register_forward_pre_hook(save_block_input))
        stack.enter_context(parent_block.register_forward_hook(save_block_output))
        stack.enter_context(head_tap.register_forward_hook(save_head_input))
        logits = full.module(*full.args, **full.kwargs)

    assert block.args[0].shape == activations["block_input"].shape
    assert head.args[0].shape == activations["head_input"].shape
    with torch.no_grad():
        torch.testing.assert_close(
            block.module(activations["block_input"]), activations["block_output"]
        )
        torch.testing.assert_close(head.module(activations["head_input"]), logits)

    torch.testing.assert_close(block.module.state_dict(), parent_block.state_dict())
    parent_head_state = tuple(
        tensor
        for path in head_paths
        for tensor in full.module.get_submodule(path).state_dict().values()
    )
    torch.testing.assert_close(tuple(head.module.state_dict().values()), parent_head_state)


@pytest.mark.parametrize("component", ["block/stages.1.0", "head", "model"])
def test_mobileone_reparameterization_preserves_outputs(component: str) -> None:
    original = load_case(f"timm/mobileone_s0/{component}")
    fused = load_case(f"timm/mobileone_s0@reparameterized/{component}")

    assert torch.equal(original.args[0], fused.args[0])
    with torch.no_grad():
        expected = original.module(*original.args, **original.kwargs)
        actual = fused.module(*fused.args, **fused.kwargs)

    roundoff_atol = 32 * torch.finfo(expected.dtype).eps * expected.abs().max().item()
    torch.testing.assert_close(actual, expected, rtol=0, atol=roundoff_atol)

    if component == "block/stages.1.0":
        assert original.module.reparam_conv is None
        assert isinstance(fused.module.reparam_conv, nn.Conv2d)
