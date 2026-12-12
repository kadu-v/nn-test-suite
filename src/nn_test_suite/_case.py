from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from torch import nn


@dataclass(frozen=True, slots=True, eq=False)
class Case:
    """A module and the arguments for one example forward call."""

    id: str
    module: nn.Module
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


type CaseFactory = Callable[[int], Case]
