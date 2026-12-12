import pytest

from nn_test_suite import list_cases, load_case
from nn_test_suite.providers.timm.catalog import MODEL_NAMES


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
    additional_ids = {f"timm/{name}/model" for name in MODEL_NAMES}
    assert len(MODEL_NAMES) == len(additional_ids) == 100
    assert not additional_ids.intersection(original_ids)
    assert list_cases() == tuple(sorted((*original_ids, *additional_ids)))


def test_unregistered_case_raises_key_error() -> None:
    case_id = "timm/vit_huge_patch14_224/model"
    with pytest.raises(KeyError) as error:
        load_case(case_id)
    assert error.value.args == (case_id,)
