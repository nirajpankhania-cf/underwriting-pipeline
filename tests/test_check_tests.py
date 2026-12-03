from pathlib import Path

import pytest
from conftest import load_script

CHECK_TESTS = load_script("check_tests")

SECTION = "# ---------- unit ----------\n\n\n"
NAME = "test_unit_condition_expected"


def _file(body: str = "assert True", *, name: str = NAME, above: str = "") -> str:
    # A test file with a section comment and one test, `above` going before the test (imports,
    # decorators) and `body` inside it.
    indented = "".join(f"    {line}\n" for line in body.splitlines())
    return f"{SECTION}{above}def {name}() -> None:\n{indented}"


CLEAN = _file()
SLOW = "import pytest\n\n\n@pytest.mark.slow\n@pytest.mark.eval\n"
REAL_FIXTURE = (
    SECTION + "import pytest\n\n\n@pytest.fixture\ndef real_client() -> object:\n"
    "    return FoundryAdapter()\n\n\n@pytest.mark.slow\n@pytest.mark.eval\n"
)

# One small test file per rule, and a phrase from the finding it must produce.
RULES = [
    pytest.param('"""Docstring."""\n' + CLEAN, "module docstring", id="module-docstring"),
    pytest.param(CLEAN + "\n\nprint('x')\n", "print()", id="print"),
    pytest.param("from test_other import X\n" + CLEAN, "imports from test_other", id="test-import"),
    pytest.param(
        "from underwriting.llm import _first_line\n" + CLEAN, "private name", id="private-import"
    ),
    pytest.param("from unittest import mock\n" + CLEAN, "unittest.mock", id="mock-module"),
    pytest.param("from unittest.mock import patch\n" + CLEAN, "unittest.mock", id="mock-name"),
    pytest.param(CLEAN + "\n\ndef helper() -> None:\n    pass\n", "not prefixed _", id="helper"),
    pytest.param(
        CLEAN + "\n\ndef _helper() -> None:\n    assert True\n",
        "assert inside helper",
        id="helper-assert",
    ),
    pytest.param(_file('"""Doc."""\nassert True'), "docstring on", id="test-docstring"),
    pytest.param(_file("pass"), "no assert", id="no-assert"),
    pytest.param(_file("assert True\n" * 5), "5 asserts", id="five-asserts"),
    pytest.param(_file(name="test_unit_reads_and_writes"), "and/works/correct", id="and-in-name"),
    pytest.param(_file(name="test_unit"), "short of", id="short-name"),
    pytest.param(_file("if True:\n    assert True"), "If in test body", id="if-in-body"),
    pytest.param(
        _file(above="import pytest\n\n\n@pytest.mark.parametrize('x', [1])\n"),
        "parametrize without ids",
        id="parametrize-without-ids",
    ),
    pytest.param(
        _file(above="import pytest\n\n\n@pytest.mark.xfail(reason='bug 1')\n"),
        "xfail without strict=True",
        id="xfail-not-strict",
    ),
    pytest.param(_file(above=SLOW), "not named test_real_", id="slow-not-real"),
    pytest.param(
        _file(
            name="test_real_unit_condition_expected", above="import pytest\n\n\n@pytest.mark.eval\n"
        ),
        "lacks mark.slow",
        id="real-not-slow",
    ),
    pytest.param(
        _file(
            name="test_real_unit_condition_expected", above="import pytest\n\n\n@pytest.mark.slow\n"
        ),
        "lacks mark.eval",
        id="real-not-eval",
    ),
    pytest.param(
        _file(name="test_real_unit_condition_expected", above=SLOW)
        + f"\n\ndef {NAME}_too() -> None:\n    assert True\n",
        "a fast test sits below a slow one",
        id="fast-below-slow",
    ),
    pytest.param(CLEAN.removeprefix(SECTION), "no section comments", id="no-sections"),
    pytest.param(
        _file("assert (1, 2, 3) == (1, 2, 3)"), "tuple of 3+ values", id="tuple-packed-assert"
    ),
    pytest.param(
        _file("with pytest.raises(ValueError):\n    int('x')", above="import pytest\n\n\n"),
        "broad type",
        id="broad-raises",
    ),
    pytest.param(_file("monkeypatch.setattr(x, 'y', 1)\nassert True"), "patches", id="setattr"),
    pytest.param(_file("time.sleep(1)\nassert True"), "really sleeps", id="sleep"),
    pytest.param(_file("FoundryAdapter()\nassert True"), "outside a test_real_", id="bare-adapter"),
    pytest.param(
        _file("OpenAICompatAdapter()\nassert True"), "outside a test_real_", id="bare-fallback"
    ),
    pytest.param(
        "class TestUnit:\n" + _file("pass").replace("\n", "\n    ").replace("() ->", "(self) ->"),
        "no assert",
        id="method-in-test-class",
    ),
    pytest.param(_file("pass").replace("def ", "async def "), "no assert", id="async-test"),
]

# Files each rule must leave alone.
ALLOWED = [
    pytest.param(CLEAN, id="clean"),
    pytest.param(_file("assert True\n" * 4), id="four-asserts"),
    pytest.param(_file("assert (1, 2) == (1, 2)"), id="pair-assert"),
    pytest.param(
        _file("# allow: no assert; the fake fails the test if it is called\nrun()"),
        id="exploding-fake",
    ),
    pytest.param(
        _file(
            "with pytest.raises(ValueError, match='x'):\n    int('x')", above="import pytest\n\n\n"
        ),
        id="raises-with-match",
    ),
    pytest.param(
        _file(
            "with pytest.raises(KeyError) as raised:\n    {}['x']\n\n"
            "assert raised.value.args == ('x',)",
            above="import pytest\n\n\n",
        ),
        id="raises-then-assert",
    ),
    pytest.param(
        _file("with pytest.raises(Exception):  # allow: any error is the contract\n    f()"),
        id="raises-allowed",
    ),
    pytest.param(
        _file("time.sleep(0.01)  # allow: duration is what is measured\nassert True"),
        id="sleep-allowed",
    ),
    pytest.param(
        _file(
            "FoundryAdapter()\nassert True", name="test_real_unit_condition_expected", above=SLOW
        ),
        id="adapter-in-real-test",
    ),
    pytest.param(
        REAL_FIXTURE + "def test_real_unit_condition_expected(real_client: object) -> None:\n"
        "    assert real_client\n",
        id="adapter-in-fixture-of-real-tests",
    ),
    pytest.param(
        _file(above="import pytest\n\n\n@pytest.mark.xfail(strict=True, reason='bug 1')\n"),
        id="strict-xfail",
    ),
]


def _findings(tmp_path: Path, source: str, name: str = "test_sample.py") -> str:
    (tmp_path / name).write_text(source, encoding="utf-8")
    return "\n".join(CHECK_TESTS.check(tmp_path))


# ---------- scripts/check_tests.py ----------


@pytest.mark.parametrize(("source", "finding"), RULES)
def test_check_tests_rule_broken_reports_it(tmp_path: Path, source: str, finding: str) -> None:
    assert finding in _findings(tmp_path, source)


@pytest.mark.parametrize("source", ALLOWED)
def test_check_tests_file_keeping_the_rules_has_no_findings(tmp_path: Path, source: str) -> None:
    assert _findings(tmp_path, source) == ""


def test_check_tests_same_test_name_in_two_files_reports_both(tmp_path: Path) -> None:
    (tmp_path / "test_one.py").write_text(CLEAN, encoding="utf-8")

    found = _findings(tmp_path, CLEAN, "test_two.py")

    assert found == f"{NAME} is defined in test_one.py, test_two.py"


def test_check_tests_conftest_helper_with_an_assert_reports_it(tmp_path: Path) -> None:
    conftest = SECTION + "def shared() -> None:\n    assert True\n"

    assert "assert inside helper shared" in _findings(tmp_path, conftest, "conftest.py")


def test_check_tests_conftest_shared_helper_with_docstring_has_no_findings(tmp_path: Path) -> None:
    conftest = '"""Shared."""\n' + SECTION + 'def shared() -> None:\n    """Doc."""\n'

    assert _findings(tmp_path, conftest, "conftest.py") == ""


def test_check_tests_main_with_findings_exits_one(tmp_path: Path) -> None:
    (tmp_path / "test_sample.py").write_text(_file("pass"), encoding="utf-8")

    with pytest.raises(SystemExit) as exited:
        CHECK_TESTS.main([str(tmp_path)])

    assert exited.value.code == 1


def test_check_tests_main_clean_directory_prints_no_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "test_sample.py").write_text(CLEAN, encoding="utf-8")

    with pytest.raises(SystemExit):
        CHECK_TESTS.main([str(tmp_path)])

    assert capsys.readouterr().out == "no findings\n"
