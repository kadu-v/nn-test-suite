from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from torch import nn

type ExampleInputs = tuple[tuple[Any, ...], dict[str, Any]]


@dataclass(frozen=True, slots=True)
class SubmoduleSpec:
    keys: tuple[str, ...]
    sample_inputs: Callable[[str, nn.Module, tuple[Any, ...], dict[str, Any]], ExampleInputs]


@dataclass(frozen=True, slots=True, eq=False)
class Case:
    """A module and the arguments for one example forward call."""

    id: str
    module: nn.Module
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    _submodule: SubmoduleSpec | None = field(default=None, repr=False, kw_only=True)

    @property
    def submodule_keys(self) -> tuple[str, ...]:
        """Return the registered submodule paths in order."""
        return self._submodule.keys if self._submodule is not None else ()

    @property
    def submodule_key(self) -> str | None:
        """Return the first registered submodule path, if present."""
        keys = self.submodule_keys
        return keys[0] if keys else None

    def submodule_inputs(self, key: str | None = None) -> ExampleInputs:
        """Generate arguments for a registered submodule, defaulting to the first."""
        if key is None:
            key = self.submodule_key
            if key is None:
                raise ValueError(f"Case {self.id!r} has no representative submodule")

        submodule = self._submodule
        if submodule is None or key not in submodule.keys:
            raise KeyError(key)
        return submodule.sample_inputs(key, self.module, self.args, self.kwargs)


type CaseFactory = Callable[[int], Case]
