"""lazy_import: deferred execution, attribute access, caching, sys.modules."""

import sys
from pathlib import Path

import pytest

from adamu_pnp.lazy import lazy_import

MODULE_NAME = "adamu_lazy_probe_mod"


@pytest.fixture
def probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Write a tiny module that records its own execution, and put it on sys.path.

    Args:
        tmp_path: Pytest temporary directory.
        monkeypatch: Pytest monkeypatch, used to restore sys.path and sys.modules.

    Returns:
        The probe module name.
    """
    log = tmp_path / "executed.txt"
    (tmp_path / f"{MODULE_NAME}.py").write_text(
        f"from pathlib import Path\nPath({str(log)!r}).write_text('ran')\nVALUE = 7\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, MODULE_NAME, raising=False)
    yield MODULE_NAME
    sys.modules.pop(MODULE_NAME, None)


def test_not_executed_until_attribute_access(probe: str, tmp_path: Path) -> None:
    log = tmp_path / "executed.txt"
    module = lazy_import(probe)

    assert not log.exists()
    assert module.VALUE == 7
    assert log.read_text() == "ran"


def test_repeated_calls_return_same_module(probe: str) -> None:
    first = lazy_import(probe)
    second = lazy_import(probe)

    assert first is second


def test_registered_in_sys_modules(probe: str) -> None:
    module = lazy_import(probe)

    assert sys.modules[probe] is module


def test_reuses_already_imported_module() -> None:
    assert lazy_import("json") is sys.modules["json"]


def test_missing_module_raises() -> None:
    with pytest.raises(ModuleNotFoundError, match="adamu_no_such_module"):
        lazy_import("adamu_no_such_module")
