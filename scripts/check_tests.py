"""Scan tests/ against the aaa-unit-testing review checklist and print one line per finding.

Usage: python scripts/check_tests.py [directory]   (default tests/; exit code 1 on findings)

Scans every test_*.py file and conftest.py. A test is a top-level function, async or not, or
a method of a Test class, whose name starts with test_. Flags:

- files: a module docstring (conftest.py may have one), print(), an import from another test
  file, an import of a _private name from underwriting, unittest.mock, no section comments,
  a fast test below a slow one;
- helpers: a name without a leading underscore and a docstring (conftest.py, whose names
  are shared, may have both), an assert inside one;
- tests: no assert, more than four asserts (a hint that the test checks two behaviours), a
  name with "and", "works" or "correct" or short of unit_condition_expected, for/if/while in
  the body, a docstring, parametrize without ids, a slow test not named test_real_, a
  test_real_ without the slow and eval markers, xfail without strict=True and a reason, an
  assert comparing a tuple of three or more values, the same name in two files;
- lines: pytest.raises on Exception, ValueError, KeyError or ValidationError with neither
  match= nor an assert on the caught error, monkeypatch.setattr, time.sleep, and
  FoundryAdapter() or OpenAICompatAdapter() with no arguments outside test_real_ tests and
  the fixtures only they use.

A `# allow: <reason>` comment on a flagged line says why a line rule does not apply there;
anywhere in a test, it lets the test have no assert, as one using an exploding fake does.
"""

import argparse
import ast
import re
import sys
from collections import defaultdict
from pathlib import Path

MAX_ASSERTS = 4
ALLOW = "# allow:"
BAD_WORDS = re.compile(r"_and_|_works|_correct")
SECTION = re.compile(r"^# -{5,} .+ -{5,}$", re.M)
BROAD_ERRORS = {"Exception", "ValueError", "KeyError", "ValidationError"}
ADAPTERS = {"FoundryAdapter", "OpenAICompatAdapter"}
BANNED_CALLS = {"monkeypatch.setattr": "patches an attribute", "time.sleep": "really sleeps"}

Function = ast.FunctionDef | ast.AsyncFunctionDef


def _decorators(fn: Function) -> list[str]:
    return [ast.unparse(d) for d in fn.decorator_list]


def _raises_calls(node: ast.AST) -> list[ast.Call]:
    if not isinstance(node, ast.With | ast.AsyncWith):
        return []
    calls = [item.context_expr for item in node.items]
    return [c for c in calls if isinstance(c, ast.Call) and ast.unparse(c.func) == "pytest.raises"]


def _has_ids(decorator: str) -> bool:
    return (
        "ids=" in decorator
        or "pytest.param" in decorator
        or bool(re.search(r"parametrize\(\s*\(?['\"][^)]*\)?,\s*[A-Z_]+\s*\)", decorator))
    )


def _broad_raises(fn: Function, lines: list[str]) -> list[int]:
    """Lines of a pytest.raises on a broad type that neither match= nor a later assert narrows."""
    found = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.With | ast.AsyncWith):
            continue
        caught = {
            item.optional_vars.id for item in node.items if isinstance(item.optional_vars, ast.Name)
        }
        for call in _raises_calls(node):
            broad = bool(call.args) and ast.unparse(call.args[0]) in BROAD_ERRORS
            if not broad or any(k.arg == "match" for k in call.keywords):
                continue
            checked = any(
                isinstance(n, ast.Name) and n.id in caught
                for a in ast.walk(fn)
                if isinstance(a, ast.Assert) and a.lineno > node.lineno
                for n in ast.walk(a)
            )
            if not checked and ALLOW not in lines[call.lineno - 1]:
                found.append(call.lineno)
    return found


def _packed_tuples(fn: Function) -> list[int]:
    """Lines of an assert that compares a tuple of three or more values."""
    return [
        a.lineno
        for a in ast.walk(fn)
        if isinstance(a, ast.Assert)
        and isinstance(a.test, ast.Compare)
        and any(
            isinstance(side, ast.Tuple) and len(side.elts) >= 3
            for side in [a.test.left, *a.test.comparators]
        )
    ]


def _check_test(path: Path, fn: Function, lines: list[str]) -> list[str]:
    where = f"{path}:{fn.lineno}: {fn.name}"
    checks = sum(isinstance(n, ast.Assert) or bool(_raises_calls(n)) for n in ast.walk(fn))
    allowed = any(ALLOW in line for line in lines[fn.lineno - 1 : fn.end_lineno])
    found = []
    if checks == 0 and not allowed:
        found.append(f"{where} has no assert")
    if checks > MAX_ASSERTS:
        found.append(f"{where} has {checks} asserts: is it one behaviour?")
    if BAD_WORDS.search(fn.name):
        found.append(f"{where} has and/works/correct in its name")
    if fn.name.count("_") < 3:
        found.append(f"{where} is short of unit_condition_expected")
    found += [
        f"{path}:{n.lineno}: {type(n).__name__} in test body {fn.name}"
        for n in ast.walk(fn)
        if isinstance(n, ast.For | ast.AsyncFor | ast.If | ast.While)
    ]
    found += [
        f"{path}:{line}: {fn.name} asserts a tuple of 3+ values" for line in _packed_tuples(fn)
    ]
    found += [
        f"{path}:{line}: {fn.name} pytest.raises on a broad type without match= or an assert"
        for line in _broad_raises(fn, lines)
    ]
    decorators = _decorators(fn)
    found += [
        f"{where} parametrize without ids"
        for d in decorators
        if "parametrize" in d and not _has_ids(d)
    ]
    found += [
        f"{where} xfail without strict=True and a reason"
        for d in decorators
        if "xfail" in d and not ("strict=True" in d and "reason=" in d)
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


def _imports(path: Path, tree: ast.Module) -> list[str]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [alias.name for alias in node.names]
            if node.module.startswith("test_"):
                found.append(f"{path}:{node.lineno}: imports from {node.module}")
            if node.module.startswith("underwriting") and any(n.startswith("_") for n in names):
                found.append(f"{path}:{node.lineno}: imports a private name from {node.module}")
            if node.module.startswith("unittest.mock") or (
                node.module == "unittest" and "mock" in names
            ):
                found.append(f"{path}:{node.lineno}: uses unittest.mock; pass a fake instead")
        if isinstance(node, ast.Import) and any(
            alias.name.startswith("unittest.mock") for alias in node.names
        ):
            found.append(f"{path}:{node.lineno}: uses unittest.mock; pass a fake instead")
    return found


def _calls(path: Path, tree: ast.Module, lines: list[str]) -> list[str]:
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or ALLOW in lines[node.lineno - 1]:
            continue
        name = ast.unparse(node.func)
        if name == "print":
            found.append(f"{path}:{node.lineno}: print()")
        if name in BANNED_CALLS:
            found.append(f"{path}:{node.lineno}: {name} {BANNED_CALLS[name]}")
    return found


def _bare_adapters(
    path: Path, tree: ast.Module, tests: list[Function], lines: list[str]
) -> list[str]:
    """No-argument adapter calls, which read real keys, outside real tests and their fixtures."""
    users = defaultdict(set)
    for test in tests:
        for arg in test.args.args:
            users[arg.arg].add(test.name.startswith("test_real_"))
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    real = {
        fn.name for fn in functions if fn.name.startswith("test_real_") or users[fn.name] == {True}
    }
    inside = {
        id(node): fn.name for fn in functions for node in ast.walk(fn) if isinstance(node, ast.Call)
    }
    return [
        f"{path}:{node.lineno}: {ast.unparse(node)} outside a test_real_ test or its fixture"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) in ADAPTERS
        and not node.args
        and not node.keywords
        and inside.get(id(node)) not in real
        and ALLOW not in lines[node.lineno - 1]
    ]


def _tests(tree: ast.Module) -> list[Function]:
    functions: list[Function] = [
        n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    methods = [
        m
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name.startswith("Test")
        for m in c.body
        if isinstance(m, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    return [fn for fn in functions + methods if fn.name.startswith("test_")]


def _check_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tree = ast.parse(text)
    shared = path.name == "conftest.py"  # its names and docstrings are the suite's shared API
    tests = _tests(tree)
    found = [f"{path}: module docstring"] if ast.get_docstring(tree) and not shared else []
    found += _imports(path, tree) + _calls(path, tree, lines)
    found += _bare_adapters(path, tree, tests, lines)
    for fn in tests:
        if ast.get_docstring(fn):
            found.append(f"{path}:{fn.lineno}: docstring on {fn.name}")
        found += _check_test(path, fn, lines)
    helpers = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and not n.name.startswith("test_")
    ]
    for fn in helpers:
        fixture = any("fixture" in d for d in _decorators(fn))
        if not shared and ast.get_docstring(fn):
            found.append(f"{path}:{fn.lineno}: docstring on {fn.name}")
        if not shared and not fixture and not fn.name.startswith("_"):
            found.append(f"{path}:{fn.lineno}: helper {fn.name} not prefixed _")
        if any(isinstance(n, ast.Assert) for n in ast.walk(fn)):
            found.append(f"{path}:{fn.lineno}: assert inside helper {fn.name}")
    fast = [fn.lineno for fn in tests if not fn.name.startswith("test_real_")]
    slow = [fn.lineno for fn in tests if fn.name.startswith("test_real_")]
    if fast and slow and min(slow) < max(fast):
        found.append(f"{path}: a fast test sits below a slow one")
    if not SECTION.search(text):
        found.append(f"{path}: no section comments")
    return found


def _duplicate_names(paths: list[Path]) -> list[str]:
    files = defaultdict(list)
    for path in paths:
        for fn in _tests(ast.parse(path.read_text(encoding="utf-8"))):
            files[fn.name].append(path.name)
    return [
        f"{name} is defined in {', '.join(where)}"
        for name, where in files.items()
        if len(where) > 1
    ]


def check(root: Path) -> list[str]:
    """One line per finding in conftest.py and the test files under `root`."""
    paths = sorted(root.glob("test_*.py")) + sorted(root.glob("conftest.py"))
    return [line for path in paths for line in _check_file(path)] + _duplicate_names(paths)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("tests"))
    findings = check(parser.parse_args(argv).root)
    print("\n".join(findings) or "no findings")
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
