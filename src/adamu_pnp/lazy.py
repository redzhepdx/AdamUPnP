"""Lazy module import: the module body runs on first attribute access."""

import importlib.util
import sys
from types import ModuleType


def lazy_import(name: str) -> ModuleType:
    """Return a module whose body does not run until an attribute is read.

    Wraps ``importlib.util.LazyLoader``. The module is registered in
    ``sys.modules`` at once, so later ``import name`` statements share it. A
    module that is already in ``sys.modules`` is returned unchanged.

    Args:
        name: Absolute dotted module name, e.g. ``"wandb"`` or ``"torch.nn"``.

    Returns:
        The module object. It is a lazy stub until the first attribute access.

    Raises:
        ModuleNotFoundError: If no spec or loader exists for ``name``.
    """

    if name in sys.modules:
        return sys.modules[name]

    spec = importlib.util.find_spec(name)

    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(f"lazy_import: module {name!r} cannot be found", name=name)

    spec.loader = importlib.util.LazyLoader(spec.loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
