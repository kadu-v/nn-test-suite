# NN Test Suite

Reproducible PyTorch modules and example inputs for neural network compiler
and runtime tests.

## Install

Add the `v0.1.0` release with the `timm` extra to your project.

```sh
uv add 'nn-test-suite[timm] @ git+ssh://git@github.com/kadu-v/nn-test-suite.git' --tag v0.1.0
```

## Use a case

```python
import torch
from nn_test_suite import load_case

case = load_case("timm/regnety_016/model", seed=42)
with torch.no_grad():
    output = case.module(*case.args, **case.kwargs)
    for key in case.submodule_keys:
        block = case.module.get_submodule(key)
        args, kwargs = case.submodule_inputs(key)
        block_output = block(*args, **kwargs)
```

Use `list_cases()` to list case IDs. For models, tested blocks, and papers,
see the [timm catalog](src/nn_test_suite/providers/timm/README.md).

## Run tests

The tests check CPU forward execution and Torch-MLIR export to Linalg on Tensors.

```sh
uv run pytest
```
