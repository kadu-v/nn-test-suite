from functools import partial

from ..._case import CaseFactory
from .catalog import MODEL_BLOCK_PATHS
from .common import build_model_case

CASES: dict[str, CaseFactory] = {}
for _model_name, _block_paths in MODEL_BLOCK_PATHS.items():
    _case_id = f"timm/{_model_name}/model"
    CASES[_case_id] = partial(build_model_case, _case_id, _model_name, _block_paths)
