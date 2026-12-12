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

Run your script from this checkout with `uv run`. The development environment
includes the timm provider.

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

## Load representative blocks

Each whole-model case lists its representative submodules in `submodule_keys`.
Use a key to look up the submodule on the model and get its forward arguments.

```python
import torch
from nn_test_suite import load_case

case = load_case("timm/regnety_016/model", seed=42)
for key in case.submodule_keys:  # "s2.b1", "s2.b2"
    block = case.module.get_submodule(key)
    args, kwargs = case.submodule_inputs(key)
    with torch.no_grad():
        output = block(*args, **kwargs)
```

`submodule_inputs(key)` runs the model up to the block, then creates a seeded
random tensor with the observed feature shape. It keeps auxiliary arguments such
as spatial sizes and rotary embeddings. Each call returns fresh example inputs.
`submodule_key` and `submodule_inputs()` select the first registered key.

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

## Run the tests

Run `uv run pytest` from this checkout. uv installs the development dependencies
and pytest prints a result for each case on its own line. A whole-model test
runs the model and all its representative blocks on CPU. New cases appear
automatically under their case IDs.

Use `uv run pytest --collect-only -q` to list the tests, or
`uv run pytest tests/test_model_cases.py -k inception_v3` to run the Inception v3
model case.

## Add a timm case

For a whole-model case, add its timm name and ordered block paths to
`src/nn_test_suite/providers/timm/catalog.py` and run `uv run pytest`.
Choose a path for each distinct operation pattern you want to cover, such as a
block with downsampling and a block with an identity shortcut.

For a model with block and head cases, register its whole model, block, and
head together.

1. Choose representative block paths and a classification head boundary.
2. Add a head builder under `src/nn_test_suite/providers/timm/`. Return the head
   module and the input shape observed at its boundary.
3. Register the model, block paths, and head builder in
   `src/nn_test_suite/providers/timm/registry.py`. The first block path gets
   the standalone `block/<path>` case.
4. Check the standalone components against the original model.
   Run `uv run pytest`.
