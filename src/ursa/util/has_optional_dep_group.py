"""Check whether the modules in an optional dependency group are available."""

import importlib
from collections.abc import Iterable


def has_optional_dep_group(dep: str | list[str]) -> bool:
    """Return whether each module required by ``dep`` can be imported."""
    deps: Iterable[str] = [dep] if isinstance(dep, str) else dep
    for module in deps:
        try:
            importlib.import_module(module)
        except Exception:
            return False
    return True
