from ._case import Case, CaseFactory
from .providers.timm.registry import CASES as TIMM_CASES

_REGISTRY: dict[str, CaseFactory] = {**TIMM_CASES}


def list_cases() -> tuple[str, ...]:
    """Return the registered case IDs in sorted order."""
    return tuple(sorted(_REGISTRY))


def load_case(case_id: str, *, seed: int = 0) -> Case:
    """Build an independent case with reproducible weights and example inputs."""
    return _REGISTRY[case_id](seed)
