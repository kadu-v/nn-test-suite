import socket
from contextlib import ExitStack
from importlib.util import find_spec

import pytest
import torch
from torch import Tensor, nn

from nn_test_suite import Case, list_cases, load_case
from nn_test_suite.providers.timm.catalog import MODEL_NAMES

pytestmark = pytest.mark.skipif(find_spec("timm") is None, reason="requires timm")

_NEW_MODEL_IDS = {f"timm/{name}/model" for name in MODEL_NAMES}
_MODEL_EXAMPLES = {
    "resnet50": (3, 224, 224),
    "inception_v3": (3, 299, 299),
    "mobilenetv4_hybrid_medium": (3, 256, 256),
    "efficientnet_b3": (3, 288, 288),
    "convnext_tiny": (3, 224, 224),
    "fastvit_t8": (3, 256, 256),
    "vit_base_patch16_384": (3, 384, 384),
    "swinv2_tiny_window8_256": (3, 256, 256),
    "levit_128": (3, 224, 224),
    "vit_small_patch14_dinov2": (3, 518, 518),
    "vit_base_patch16_siglip_224": (3, 224, 224),
}


def test_catalog_contains_only_registered_timm_models() -> None:
    import timm

    assert set(MODEL_NAMES) <= set(timm.list_models())


@pytest.mark.parametrize(
    ("case_id", "input_size"),
    [(case_id, None) for case_id in list_cases() if case_id not in _NEW_MODEL_IDS]
    + [(f"timm/{name}/model", size) for name, size in _MODEL_EXAMPLES.items()],
)
def test_case_runs_offline(
    case_id: str, input_size: tuple[int, int, int] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_on_connection(*args, **kwargs):
        pytest.fail("Loading and running a case must work offline")

    monkeypatch.setattr(socket.socket, "connect", fail_on_connection)
    monkeypatch.setattr(socket.socket, "connect_ex", fail_on_connection)
    monkeypatch.setattr(socket, "getaddrinfo", fail_on_connection)

    case = load_case(case_id)
    assert isinstance(case, Case)
    assert case.id == case_id
    assert isinstance(case.module, nn.Module)
    assert all(not module.training for module in case.module.modules())
    assert len(case.args) == 1
    assert not case.kwargs
    assert case.args[0].dtype == torch.float32
    assert case.args[0].device.type == "cpu"
    if input_size is not None:
        assert case.args[0].shape == (1, *input_size)

    with torch.no_grad():
        output = case.module(*case.args, **case.kwargs)
    assert output.numel() > 0
    assert torch.isfinite(output).all()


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
