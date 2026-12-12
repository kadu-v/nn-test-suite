import subprocess
import sys

import pytest

from nn_test_suite import list_cases, load_case


def test_listing_cases_does_not_import_timm() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from nn_test_suite import list_cases; "
            "assert list_cases(); assert 'timm' not in sys.modules",
        ],
        check=True,
    )


@pytest.mark.parametrize("case_id", ["timm/resnet18/model", "timm/inception_v3/model"])
def test_missing_timm_reports_install_command(
    case_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "timm", None)

    assert list_cases()
    with pytest.raises(ImportError, match=r"pip install 'nn-test-suite\[timm\]'"):
        load_case(case_id)
