import pytest
from torch import nn

from nn_test_suite import Case, list_cases, load_case
from nn_test_suite.providers.timm.catalog import MODEL_BLOCK_PATHS


def test_case_ids_are_stable() -> None:
    original_ids = (
        "timm/mobileone_s0/block/stages.1.0",
        "timm/mobileone_s0/head",
        "timm/mobileone_s0/model",
        "timm/mobileone_s0@reparameterized/block/stages.1.0",
        "timm/mobileone_s0@reparameterized/head",
        "timm/mobileone_s0@reparameterized/model",
        "timm/resnet18/block/layer2.0",
        "timm/resnet18/head",
        "timm/resnet18/model",
        "timm/vit_tiny_patch16_224/block/blocks.0",
        "timm/vit_tiny_patch16_224/head",
        "timm/vit_tiny_patch16_224/model",
    )
    catalog_ids = {f"timm/{name}/model" for name in MODEL_BLOCK_PATHS}
    case_ids = list_cases()
    registered_ids = set(case_ids)
    assert not catalog_ids.intersection(original_ids)
    assert set(original_ids) <= registered_ids
    assert catalog_ids <= registered_ids
    assert case_ids == tuple(sorted(registered_ids))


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
