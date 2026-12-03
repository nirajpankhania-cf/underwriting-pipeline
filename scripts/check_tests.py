"""Scan tests/ against the aaa-unit-testing review checklist and print one line per finding.

Usage: python scripts/check_tests.py [directory]   (default tests/; exit code 1 on findings)

Flags: docstrings, prints, imports from other test files, helpers without a leading underscore
or with asserts, tests with no assert (unless a `# allow: <reason>` comment in the test says
why, as for an exploding fake) or more than three, names with "and" or "works" or
"correct", for/if/while in a test body, parametrize without ids, slow tests not named
test_real_ or lacking the slow and eval markers, a fast test below a slow one, and a file
without section comments.
"""

import argparse
import ast
import re
import sys
from pathlib import Path

MAX_ASSERTS = 3
ALLOW = "# allow:"  # followed by the reason a rule does not apply here
BAD_WORDS = re.compile(r"_and_|_works|_correct")
SECTION = re.compile(r"^# -{5,} .+ -{5,}$", re.M)


def _decorators(fn: ast.FunctionDef) -> list[str]:
    return [ast.unparse(d) for d in fn.decorator_list]


def _is_raises(node: ast.AST) -> bool:
    return isinstance(node, ast.With) and "pytest.raises" in ast.unparse(node.items[0].context_expr)


def _has_ids(decorator: str) -> bool:
    return (
        "ids=" in decorator
        or "pytest.param" in decorator
        or bool(re.search(r"parametrize\(\s*\(?['\"][^)]*\)?,\s*[A-Z_]+\s*\)", decorator))
    )


def _check_test(path: Path, fn: ast.FunctionDef, lines: list[str]) -> list[str]:
    where = f"{path}:{fn.lineno}: {fn.name}"
    checks = sum(isinstance(n, ast.Assert) or _is_raises(n) for n in ast.walk(fn))
    allowed = any(ALLOW in line for line in lines[fn.lineno - 1 : fn.end_lineno])
    found = []
    if checks == 0 and not allowed:
        found.append(f"{where} has no assert")
    if checks > MAX_ASSERTS:
        found.append(f"{where} has {checks} asserts")
    if BAD_WORDS.search(fn.name):
        found.append(f"{where} has and/works/correct in its name")
    if fn.name.count("_") < 3:
        found.append(f"{where} is short of unit_condition_expected")
    found += [
        f"{path}:{n.lineno}: {type(n).__name__} in test body {fn.name}"
        for n in ast.walk(fn)
        if isinstance(n, ast.For | ast.If | ast.While)
    ]
    decorators = _decorators(fn)
    found += [
        f"{where} parametrize without ids"
        for d in decorators
        if "parametrize" in d and not _has_ids(d)
    ]
    slow = any("mark.slow" in d for d in decorators)
    real = fn.name.startswith("test_real_")
    if slow and not real:
        found.append(f"{where} is slow but not named test_real_")
    if real and not slow:
        found.append(f"{where} lacks mark.slow")
    if real and not any("mark.eval" in d for d in decorators):
        found.append(f"{where} lacks mark.eval")
    return found


def _check_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    found = [f"{path}: module docstring"] if ast.get_docstring(tree) else []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("test_"):
            found.append(f"{path}:{node.lineno}: imports from {node.module}")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
        ):
            found.append(f"{path}:{node.lineno}: print()")
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    for fn in functions:
        if ast.get_docstring(fn):
            found.append(f"{path}:{fn.lineno}: docstring on {fn.name}")
        if fn.name.startswith("test_"):
            found += _check_test(path, fn, text.splitlines())
            continue
        fixture = any("fixture" in d for d in _decorators(fn))
        if not fixture and not fn.name.startswith("_"):
            found.append(f"{path}:{fn.lineno}: helper {fn.name} not prefixed _")
        if any(isinstance(n, ast.Assert) for n in ast.walk(fn)):
            found.append(f"{path}:{fn.lineno}: assert inside helper {fn.name}")
    fast = [
        fn.lineno
        for fn in functions
        if fn.name.startswith("test_") and not fn.name.startswith("test_real_")
    ]
    slow = [fn.lineno for fn in functions if fn.name.startswith("test_real_")]
    if fast and slow and min(slow) < max(fast):
        found.append(f"{path}: a fast test sits below a slow one")
    if not SECTION.search(text):
        found.append(f"{path}: no section comments")
    return found


def check(root: Path) -> list[str]:
    """One line per finding in the test files under `root`."""
    return [line for path in sorted(root.glob("test_*.py")) for line in _check_file(path)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("tests"))
    findings = check(parser.parse_args(argv).root)
    print("\n".join(findings) or "no findings")
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
