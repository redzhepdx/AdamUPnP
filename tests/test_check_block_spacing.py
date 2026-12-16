"""check_block_spacing: before/after cases for the blank-line rule."""

import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_block_spacing.py"
SPEC = importlib.util.spec_from_file_location("check_block_spacing", TOOL)
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)

CASES = {
    "glued_if_for_return": (
        "def f(xs):\n    a = 1\n    if a:\n        pass\n    for x in xs:\n        pass\n    return a\n",
        "def f(xs):\n    a = 1\n\n    if a:\n        pass\n\n    for x in xs:\n        pass\n\n    return a\n",
    ),
    "first_and_last_exempt": (
        "def f(xs):\n    for x in xs:\n        pass\n",
        "def f(xs):\n    for x in xs:\n        pass\n",
    ),
    "elif_else_untouched": (
        "a = 1\nif a:\n    pass\nelif a > 1:\n    pass\nelse:\n    pass\nb = 2\n",
        "a = 1\n\nif a:\n    pass\nelif a > 1:\n    pass\nelse:\n    pass\n\nb = 2\n",
    ),
    "try_except_finally": (
        "a = 1\ntry:\n    a = 2\nexcept OSError:\n    a = 3\nelse:\n    a = 4\nfinally:\n    a = 5\nb = a\n",
        "a = 1\n\ntry:\n    a = 2\nexcept OSError:\n    a = 3\nelse:\n    a = 4\nfinally:\n    a = 5\n\nb = a\n",
    ),
    "while_and_async_for": (
        "async def f(xs):\n    a = 1\n    while a:\n        a -= 1\n    async for x in xs:\n        pass\n    return a\n",
        "async def f(xs):\n    a = 1\n\n    while a:\n        a -= 1\n\n    async for x in xs:\n        pass\n\n    return a\n",
    ),
    "comment_above_block": (
        "a = 1\n# explain the loop\nfor x in a:\n    pass\nb = 2\n",
        "a = 1\n\n# explain the loop\nfor x in a:\n    pass\n\nb = 2\n",
    ),
    "trailing_comment_inside_block": (
        "if a:\n    b = 1\n    # still in the if\nc = 2\n",
        "if a:\n    b = 1\n    # still in the if\n\nc = 2\n",
    ),
    "one_line_if": (
        "a = 1\nif a: b = 2\nc = 3\n",
        "a = 1\n\nif a: b = 2\n\nc = 3\n",
    ),
    "nested_bodies": (
        "def f(xs):\n    for x in xs:\n        y = x\n        if y:\n            y = 1\n        z = y\n    return 0\n",
        "def f(xs):\n    for x in xs:\n        y = x\n\n        if y:\n            y = 1\n\n        z = y\n\n    return 0\n",
    ),
    "docstring_then_block": (
        'def f(a):\n    """Doc."""\n    if a:\n        return 1\n    return 0\n',
        'def f(a):\n    """Doc."""\n\n    if a:\n        return 1\n\n    return 0\n',
    ),
    "match_untouched_inner_checked": (
        "match a:\n    case 1:\n        b = 1\n        if b:\n            pass\n        c = 2\n    case _:\n        pass\n",
        "match a:\n    case 1:\n        b = 1\n\n        if b:\n            pass\n\n        c = 2\n    case _:\n        pass\n",
    ),
    "line_continuation": (
        "a = 1 + \\\n    2\nif a:\n    b = 1 + \\\n        2\nc = 3\n",
        "a = 1 + \\\n    2\n\nif a:\n    b = 1 + \\\n        2\n\nc = 3\n",
    ),
    "multiline_string_with_blank": (
        'a = """x\n\ny"""\nif a:\n    pass\nb = 1\n',
        'a = """x\n\ny"""\n\nif a:\n    pass\n\nb = 1\n',
    ),
    "adjacent_blocks": (
        "a = 1\nif a:\n    pass\nfor x in a:\n    pass\nb = 2\n",
        "a = 1\n\nif a:\n    pass\n\nfor x in a:\n    pass\n\nb = 2\n",
    ),
    "except_body_block": (
        "try:\n    a = 1\nexcept OSError:\n    b = 1\n    if b:\n        pass\n    c = 2\n",
        "try:\n    a = 1\nexcept OSError:\n    b = 1\n\n    if b:\n        pass\n\n    c = 2\n",
    ),
    "def_decorator_untouched": (
        "@dec\ndef f():\n    pass\n\n\n@dec\ndef g():\n    pass\n",
        "@dec\ndef f():\n    pass\n\n\n@dec\ndef g():\n    pass\n",
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_fix_matches_expected(name: str) -> None:
    before, after = CASES[name]

    assert checker.fix_source(before) == after


@pytest.mark.parametrize("name", list(CASES))
def test_fixed_source_is_clean_and_idempotent(name: str) -> None:
    after = CASES[name][1]

    assert checker.find_violations(after) == []
    assert checker.fix_source(after) == after


@pytest.mark.parametrize("name", [n for n in CASES if CASES[n][0] != CASES[n][1]])
def test_broken_source_has_violations(name: str) -> None:
    assert checker.find_violations(CASES[name][0])


def test_cli_reports_and_fixes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "pkg" / "mod.py"
    target.parent.mkdir()
    target.write_text(CASES["glued_if_for_return"][0])

    assert checker.main([str(tmp_path)]) == 1
    assert f"{target}:3: missing blank line before `if`" in capsys.readouterr().out
    assert checker.main(["--fix", str(tmp_path)]) == 1
    assert target.read_text() == CASES["glued_if_for_return"][1]
    assert checker.main([str(tmp_path)]) == 0
