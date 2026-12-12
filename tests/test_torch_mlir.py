from typing import Any

import pytest
import torch
from torch import nn
from torch_mlir import fx

from nn_test_suite import list_cases, load_case


def _verify_linalg_export(
    module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    with torch.no_grad():
        exported = torch.export.export(module, args, kwargs, strict=False)
        # This importer resolves non-persistent buffers from ExportedProgram.constants.
        lowered = fx.export_and_import(
            exported,
            output_type="linalg-on-tensors",
            experimental_support_mutation=True,
        )
        assert lowered.operation.verify()


@pytest.mark.parametrize("case_id", list_cases())
def test_torch_mlir_export(case_id: str, subtests: pytest.Subtests) -> None:
    case = load_case(case_id)

    with subtests.test(target="model"):
        _verify_linalg_export(case.module, case.args, case.kwargs)

    for key in case.submodule_keys:
        with subtests.test(target=key):
            block = case.module.get_submodule(key)
            args, kwargs = case.submodule_inputs(key)
            _verify_linalg_export(block, args, kwargs)
