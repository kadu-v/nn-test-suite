import socket

import pytest
import torch
from torch import nn

from nn_test_suite import Case, list_cases, load_case
from nn_test_suite.providers.timm.catalog import MODEL_BLOCK_PATHS


@pytest.mark.parametrize("case_id", list_cases())
def test_model_case(case_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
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
    submodule_keys = case.submodule_keys
    assert len(submodule_keys) == len(set(submodule_keys))
    if case_id.startswith("timm/"):
        from timm.data import resolve_model_data_config

        model_name = case_id.split("/")[1]
        input_size = resolve_model_data_config(case.module)["input_size"]
        assert case.args[0].shape == (1, *input_size)
        assert submodule_keys == MODEL_BLOCK_PATHS[model_name]

    with torch.no_grad():
        for key in submodule_keys:
            try:
                block = case.module.get_submodule(key)
                args, kwargs = case.submodule_inputs(key)
                block_output = block(*args, **kwargs)
                assert block_output.numel() > 0
                assert torch.isfinite(block_output).all()
            except Exception as error:
                error.add_note(f"Representative submodule: {key}")
                raise

        output = case.module(*case.args, **case.kwargs)
    assert output.numel() > 0
    assert torch.isfinite(output).all()
