from pathlib import Path

import pytest
from conftest import load_script

CHECK_TESTS = load_script("check_tests")

SECTION = "# ---------- unit ----------\n\n\n"
CLEAN = SECTION + "def test_unit_condition_expected() -> None:\n    assert True\n"

# One small test file per rule, and a phrase from the finding it must produce.
RULES = [
    pytest.param('"""Docstring."""\n' + CLEAN, "module docstring", id="module-docstring"),
    pytest.param(CLEAN + "\n\nprint('x')\n", "print()", id="print"),
    pytest.param("from test_other import X\n" + CLEAN, "imports from test_other", id="test-import"),
    pytest.param(CLEAN + "\n\ndef helper() -> None:\n    pass\n", "not prefixed _", id="helper"),
    pytest.param(
        CLEAN + "\n\ndef _helper() -> None:\n    assert True\n",
        "assert inside helper",
        id="helper-assert",
    ),
    pytest.param(
        SECTION + 'def test_unit_condition_expected() -> None:\n    """Doc."""\n    assert True\n',
        "docstring on",
        id="test-docstring",
    ),
    pytest.param(
        SECTION + "def test_unit_condition_expected() -> None:\n    pass\n",
        "no assert",
        id="no-assert",
    ),
    pytest.param(
        SECTION + "def test_unit_condition_expected() -> None:\n" + "    assert True\n" * 9,
        "9 asserts",
        id="too-many-asserts",
    ),
    pytest.param(
        SECTION + "def test_unit_reads_and_writes() -> None:\n    assert True\n",
        "and/works/correct",
        id="and-in-name",
    ),
    pytest.param(
        SECTION + "def test_unit() -> None:\n    assert True\n", "short of", id="short-name"
    ),
    pytest.param(
        SECTION
        + "def test_unit_condition_expected() -> None:\n    if True:\n        assert True\n",
        "If in test body",
        id="if-in-body",
    ),
    pytest.param(
        SECTION + "import pytest\n\n\n@pytest.mark.parametrize('x', [1])\n"
        "def test_unit_condition_expected(x: int) -> None:\n    assert x\n",
        "parametrize without ids",
        id="parametrize-without-ids",
    ),
    pytest.param(
        SECTION + "import pytest\n\n\n@pytest.mark.slow\n@pytest.mark.eval\n"
        "def test_unit_condition_expected() -> None:\n    assert True\n",
        "not named test_real_",
        id="slow-not-real",
    ),
    pytest.param(
        SECTION + "import pytest\n\n\n@pytest.mark.eval\n"
        "def test_real_unit_condition_expected() -> None:\n    assert True\n",
        "lacks mark.slow",
        id="real-not-slow",
    ),
    pytest.param(
        SECTION + "import pytest\n\n\n@pytest.mark.slow\n"
        "def test_real_unit_condition_expected() -> None:\n    assert True\n",
        "lacks mark.eval",
        id="real-not-eval",
    ),
    pytest.param(
        SECTION + "import pytest\n\n\n@pytest.mark.slow\n@pytest.mark.eval\n"
        "def test_real_unit_condition_expected() -> None:\n    assert True\n\n\n"
        "def test_unit_condition_expected() -> None:\n    assert True\n",
        "a fast test sits below a slow one",
        id="fast-below-slow",
    ),
    pytest.param(
        "def test_unit_condition_expected() -> None:\n    assert True\n",
        "no section comments",
        id="no-sections",
    ),
]


def _findings(tmp_path: Path, source: str) -> str:
    (tmp_path / "test_sample.py").write_text(source, encoding="utf-8")
    return "\n".join(CHECK_TESTS.check(tmp_path))


# ---------- scripts/check_tests.py ----------


def test_check_tests_clean_file_has_no_findings(tmp_path: Path) -> None:
    assert _findings(tmp_path, CLEAN) == ""


@pytest.mark.parametrize(("source", "finding"), RULES)
def test_check_tests_rule_broken_reports_it(tmp_path: Path, source: str, finding: str) -> None:
    assert finding in _findings(tmp_path, source)


def test_check_tests_exploding_fake_with_allow_comment_needs_no_assert(tmp_path: Path) -> None:
    source = SECTION + (
        "def test_unit_condition_expected() -> None:\n"
        "    # allow: no assert; the fake fails the test if it is called\n"
        "    run()\n"
    )

    assert _findings(tmp_path, source) == ""


def test_check_tests_main_with_findings_exits_one(tmp_path: Path) -> None:
    (tmp_path / "test_sample.py").write_text(SECTION + "def test_unit() -> None:\n    pass\n")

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
