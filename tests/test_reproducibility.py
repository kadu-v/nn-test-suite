import pytest
import torch

from nn_test_suite import load_case

_CASE_ID = "timm/mobileone_s0@reparameterized/model"


def test_loading_preserves_cpu_rng() -> None:
    before = torch.random.get_rng_state()
    load_case(_CASE_ID, seed=42)
    assert torch.equal(torch.random.get_rng_state(), before)


def test_cases_reproduce_with_the_same_seed_and_own_their_state() -> None:
    first = load_case(_CASE_ID, seed=42)
    second = load_case(_CASE_ID, seed=42)

    assert first.module is not second.module
    assert first.kwargs is not second.kwargs
    assert torch.equal(first.args[0], second.args[0])

    first_state = first.module.state_dict()
    second_state = second.module.state_dict()
    assert first_state.keys() == second_state.keys()
    for name, tensor in first_state.items():
        assert torch.equal(tensor, second_state[name]), name

    parameter_name, parameter = next(iter(first.module.named_parameters()))
    original_weight = second_state[parameter_name].clone()
    original_input = second.args[0].clone()
    with torch.no_grad():
        parameter.add_(1)
        first.args[0].add_(1)

    assert torch.equal(second_state[parameter_name], original_weight)
    assert torch.equal(second.args[0], original_input)


def test_weight_initialization_does_not_change_example_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import timm

    first = load_case(_CASE_ID, seed=42)
    create_model = timm.create_model

    def create_model_after_random_draw(*args, **kwargs):
        torch.rand(1)
        return create_model(*args, **kwargs)

    monkeypatch.setattr(timm, "create_model", create_model_after_random_draw)
    second = load_case(_CASE_ID, seed=42)

    assert torch.equal(first.args[0], second.args[0])
    first_block_args, _ = first.submodule_inputs()
    second_block_args, _ = second.submodule_inputs()
    assert torch.equal(first_block_args[0], second_block_args[0])
    assert not torch.equal(
        next(first.module.parameters()), next(second.module.parameters())
    )
