import pytest
from torch import nn

from nn_test_suite import Case, list_cases, load_case
from nn_test_suite.providers.timm.catalog import MODEL_BLOCK_PATHS


def test_timm_case_ids_match_the_catalog() -> None:
    catalog_ids = tuple(sorted(f"timm/{name}/model" for name in MODEL_BLOCK_PATHS))
    registered_ids = tuple(case_id for case_id in list_cases() if case_id.startswith("timm/"))
    assert registered_ids == catalog_ids


def test_unregistered_case_raises_key_error() -> None:
    case_id = "timm/vit_huge_patch14_224/model"
    with pytest.raises(KeyError) as error:
        load_case(case_id)
    assert error.value.args == (case_id,)


def test_case_without_representative_submodule() -> None:
    case = Case("custom/identity/model", nn.Identity(), (), {})

    assert case.submodule_keys == ()
    assert case.submodule_key is None
    with pytest.raises(ValueError, match=case.id):
        case.submodule_inputs()
    with pytest.raises(KeyError, match="unregistered"):
        case.submodule_inputs("unregistered")
