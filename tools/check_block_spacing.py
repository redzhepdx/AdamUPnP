"""Check and fix the blank line around every if/for/while/try block.

Rule: an ``if``, ``for``, ``async for``, ``while`` or ``try`` statement has one
blank line before it and one after it. ``elif``, ``else``, ``except`` and
``finally`` belong to their statement. A block that is the first statement of its
body needs no blank line before it; the last statement of a body needs none
after it. Comment lines directly above a block (same indent, no blank between)
belong to it, so the blank line goes above the comments.

Usage:
    python3 tools/check_block_spacing.py [--fix] PATH [PATH ...]

Exit code is 1 when a violation was found (also after --fix, for the ones it
fixed), else 0.
"""

import argparse
import ast
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

BLOCK_TYPES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar)
BODY_FIELDS = ("body", "orelse", "finalbody")


class Violation(NamedTuple):
    """One missing blank line.

    Attributes:
        line: 1-based line of the block keyword.
        message: Human-readable description.
        insert_at: 0-based list index where a blank line must be inserted.
    """

    line: int
    message: str
    insert_at: int


def _indent(line: str) -> int:
    """Return the number of leading spaces and tabs of a line.

    Args:
        line: One source line.

    Returns:
        Count of leading whitespace characters.
    """
    return len(line) - len(line.lstrip())


def _is_comment(line: str) -> bool:
    """Return True when the line holds only a comment.

    Args:
        line: One source line.

    Returns:
        Whether the stripped line starts with ``#``.
    """
    return line.strip().startswith("#")


def _comment_top(lines: list[str], start: int, prev_end: int, col: int) -> int:
    """Find the first line of the comment run that sits directly above a block.

    Args:
        lines: Source lines.
        start: 1-based line of the block keyword.
        prev_end: 1-based last line of the previous sibling, or 0 if none.
        col: Column (indent) of the block.

    Returns:
        1-based line where the block, with its leading comments, begins.
    """
    top = start

    while top - 1 > prev_end and _is_comment(lines[top - 2]) and _indent(lines[top - 2]) == col:
        top -= 1

    return top


def _after_index(lines: list[str], end: int, col: int) -> int:
    """Find the list index just past a block and its deeper trailing comments.

    Args:
        lines: Source lines.
        end: 1-based last line of the block statement.
        col: Column (indent) of the block.

    Returns:
        0-based index of the first line that is not part of the block.
    """
    index = end

    while index < len(lines) and _is_comment(lines[index]) and _indent(lines[index]) > col:
        index += 1

    return index


def _check_siblings(lines: list[str], stmts: list[ast.stmt]) -> list[Violation]:
    """Check the blocks inside one statement list.

    Args:
        lines: Source lines.
        stmts: Sibling statements of one body.

    Returns:
        Violations for blocks in this list (nested bodies are not visited).
    """
    found: list[Violation] = []

    for i, stmt in enumerate(stmts):
        if not isinstance(stmt, BLOCK_TYPES):
            continue

        kind = type(stmt).__name__.lower()

        if i > 0:
            top = _comment_top(lines, stmt.lineno, stmts[i - 1].end_lineno, stmt.col_offset)

            if lines[top - 2].strip():
                found.append(Violation(stmt.lineno, f"missing blank line before `{kind}`", top - 1))

        if i < len(stmts) - 1:
            index = _after_index(lines, stmt.end_lineno, stmt.col_offset)

            if index < len(lines) and lines[index].strip():
                found.append(Violation(stmt.lineno, f"missing blank line after `{kind}`", index))

    return found


def find_violations(source: str) -> list[Violation]:
    """List every missing blank line in a source text.

    Args:
        source: Python source code.

    Returns:
        Violations sorted by line, then by insert position.

    Raises:
        SyntaxError: If the source does not parse.
    """
    tree = ast.parse(source)
    lines = source.split("\n")
    found: list[Violation] = []

    for node in ast.walk(tree):
        for field in BODY_FIELDS:
            stmts = getattr(node, field, None)

            if isinstance(stmts, list) and stmts and isinstance(stmts[0], ast.stmt):
                found.extend(_check_siblings(lines, stmts))

        if isinstance(node, (ast.ExceptHandler, ast.match_case)):
            found.extend(_check_siblings(lines, node.body))

    return sorted(set(found), key=lambda v: (v.line, v.insert_at))


def fix_source(source: str) -> str:
    """Insert the missing blank lines.

    Args:
        source: Python source code.

    Returns:
        Source with one blank line added at every violation (unchanged if none).
    """
    lines = source.split("\n")

    for index in sorted({v.insert_at for v in find_violations(source)}, reverse=True):
        lines.insert(index, "")

    return "\n".join(lines)


def iter_python_files(paths: list[Path]) -> Iterator[Path]:
    """Expand files and directories into Python files.

    Args:
        paths: Files or directories. Directories are searched recursively.

    Yields:
        Each ``.py`` file, hidden directories and ``__pycache__`` skipped.
    """

    for path in paths:
        if path.is_dir():
            for file in sorted(path.rglob("*.py")):
                skipped = [
                    p
                    for p in file.relative_to(path).parts
                    if p.startswith(".") or p == "__pycache__"
                ]

                if not skipped:
                    yield file

        else:
            yield path


def main(argv: list[str] | None = None) -> int:
    """Run the checker.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv``.

    Returns:
        Process exit code: 1 if any violation was found, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+", type=Path, help="Files or directories to check.")
    parser.add_argument("--fix", action="store_true", help="Insert the missing blank lines.")
    args = parser.parse_args(argv)
    total = 0

    for file in iter_python_files(args.paths):
        source = file.read_text()

        try:
            violations = find_violations(source)
        except SyntaxError as error:
            print(f"{file}:{error.lineno}: syntax error, skipped: {error.msg}")
            total += 1
            continue

        for violation in violations:
            print(f"{file}:{violation.line}: {violation.message}")

        total += len(violations)

        if args.fix and violations:
            file.write_text(fix_source(source))

    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
