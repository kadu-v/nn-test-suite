from functools import partial

from ..._case import CaseFactory
from . import mobileone, resnet, vit
from .catalog import MODEL_BLOCK_PATHS
from .common import build_model_case, case_factories

CASES: dict[str, CaseFactory] = {
    **case_factories(
        "mobileone_s0",
        ("stages.1.0", "stages.1.1", "stages.1.2", "stages.1.3"),
        mobileone.head,
    ),
    **case_factories(
        "mobileone_s0",
        ("stages.1.0", "stages.1.1", "stages.1.2"),
        mobileone.head,
        reparameterized=True,
    ),
    **case_factories("resnet18", ("layer2.0", "layer2.1"), resnet.head),
    **case_factories("vit_tiny_patch16_224", ("blocks.0",), vit.head, use_naflex=False),
}

for _model_name, _block_paths in MODEL_BLOCK_PATHS.items():
    _case_id = f"timm/{_model_name}/model"
    CASES[_case_id] = partial(build_model_case, _case_id, _model_name, _block_paths)
