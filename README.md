# NN Test Suite

NN Test Suite provides PyTorch modules and example inputs for neural network
compiler and runtime tests. Pass the case to the compiler or runtime you want
to test.

## Install from Git with uv

Run this command from the project that will use the test cases. The `timm`
extra installs the dependencies for the timm cases.

```sh
uv add 'nn-test-suite[timm] @ git+ssh://git@github.com/kadu-v/nn-test-suite.git' --branch main
```

The command adds the Git dependency to `pyproject.toml` and records the resolved
commit in `uv.lock`.

## Load a case

From this checkout, install the timm provider with `uv sync --extra timm`.
Run your script with `uv run --extra timm`.

```python
import torch
from nn_test_suite import list_cases, load_case

print(list_cases())
case = load_case("timm/mobileone_s0/block/stages.1.0", seed=42)

with torch.no_grad():
    output = case.module(*case.args, **case.kwargs)
```

`list_cases()` returns sorted IDs without importing timm. `load_case()` returns
a fresh `Case` with a module, a tuple of positional arguments, and a dictionary
of keyword arguments. An unknown ID raises `KeyError`.

Every timm case starts in evaluation mode with CPU `float32` tensors and
randomly initialized weights. A whole model takes a batch of one image at
the input size configured by timm. Block and head inputs use the shape observed
at the component boundary. The seed controls weights and inputs independently.
Use the same dependency versions and seed to reproduce a case. Load cases
serially when you need reproducible initialization in a multithreaded program.

## Registered cases

The [100-model catalog](src/nn_test_suite/providers/timm/catalog.py) includes
ResNet, EfficientNet, MobileNet, ConvNeXt, Swin, and other model families. Load
any of these models by its `timm/<model name>/model` ID.

```python
from nn_test_suite import load_case

case = load_case("timm/inception_v3/model", seed=42)
assert case.args[0].shape == (1, 3, 299, 299)
```

The following models also provide `block/<path>` and `head` cases under the
same prefix.

| Model name | Block path | Head boundary |
| --- | --- | --- |
| `mobileone_s0` | `stages.1.0` | Input to `final_conv`, then `final_conv` and `head` |
| `mobileone_s0@reparameterized` | `stages.1.0` | Same boundary after fusing the MobileOne model |
| `resnet18` | `layer2.0` | Input to `global_pool`, then `global_pool` and `fc` |
| `vit_tiny_patch16_224` | `blocks.0` | Normalized features, then CLS token selection, `fc_norm`, `head_drop`, and `head` |

`head` refers to the boundary in the table. For example, MobileOne's head case
includes `final_conv`, which timm runs inside `forward_features()`.

## Add a timm case

For a whole-model case, add its timm name to
`src/nn_test_suite/providers/timm/catalog.py`. Update the catalog size in
`tests/test_api.py` and run `uv run --extra timm pytest`.

For a model with block and head cases, register its whole model, block, and
head together.

1. Choose a representative block path and a classification head boundary.
2. Add a head builder under `src/nn_test_suite/providers/timm/`. Return the head
   module and the input shape observed at its boundary.
3. Register the model, block path, and head builder in
   `src/nn_test_suite/providers/timm/registry.py`.
4. Add the IDs and check the standalone components against the original model.
   Run `uv run --extra timm pytest`.
