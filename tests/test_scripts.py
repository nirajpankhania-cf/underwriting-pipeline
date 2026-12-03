import shutil
from pathlib import Path

import pytest
from conftest import COMPLETE_REPLIES, FALLBACK_TEST_MODEL, ROOT, FakeClient, load_script

RUN_CASE = load_script("run_case")
COST_REPORT = load_script("cost_report")
MUTATION_CHECK = load_script("mutation_check")

SAMPLE_TRACES = ROOT / "docs" / "sample_traces"


def _cost_analysis_block() -> str:
    # The report as docs/COST_ANALYSIS.md shows it: the first fenced block, with its last newline.
    text = (ROOT / "docs" / "COST_ANALYSIS.md").read_text(encoding="utf-8")
    return text.split("```\n")[1]


def _run_case(tmp_path: Path, *args: str, primary: FakeClient) -> None:
    # The script as a user runs it, with its files under tmp_path and a fake model, so no wait.
    dirs = ["--cases-dir", str(tmp_path / "cases"), "--traces-dir", str(tmp_path / "traces")]
    RUN_CASE.main([*args, *dirs], primary=primary, sleep=[].append)


def _reported_cases(out: str) -> list[str]:
    return [
        line.split()[1]
        for line in out.splitlines()
        if line.startswith("case ") and "model=" in line
    ]


# ---------- scripts/run_case.py ----------


def test_run_case_script_intake_timing_out_prints_three_timed_out_attempts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The fake has no replies: the injected timeouts stop every intake call before it.
    _run_case(tmp_path, "--case", "low-risk", "--inject-timeout", "intake", primary=FakeClient())

    assert capsys.readouterr().out.count("status=timeout") == 3


def test_run_case_script_intake_timing_out_prints_the_escalation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_case(tmp_path, "--case", "low-risk", "--inject-timeout", "intake", primary=FakeClient())

    out = capsys.readouterr().out

    assert "status=escalated decision=refer expected=approve" in out.splitlines()
    assert '"failed_stage":"intake"' in out


def test_run_case_script_risk_scoring_timing_out_escalates_after_two_stages_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    primary = FakeClient(*COMPLETE_REPLIES[:2])  # intake and enrichment answer

    _run_case(tmp_path, "--case", "low-risk", "--inject-timeout", "risk_scoring", primary=primary)

    assert '"failed_stage":"risk_scoring"' in capsys.readouterr().out


def test_run_case_script_rerun_says_it_removed_the_previous_trace(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_case(tmp_path, "--case", "low-risk", "--inject-timeout", "intake", primary=FakeClient())
    capsys.readouterr()

    _run_case(tmp_path, "--case", "low-risk", "--inject-timeout", "intake", primary=FakeClient())

    removed = f"removed the previous trace {tmp_path / 'traces' / 'low-risk.jsonl'}"
    assert removed in capsys.readouterr().out.splitlines()


def test_run_case_script_first_run_mentions_no_previous_trace(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_case(tmp_path, "--case", "low-risk", "--inject-timeout", "intake", primary=FakeClient())

    assert "removed the previous trace" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        pytest.param([], id="no-case"),
        pytest.param(["--case", "nobody"], id="unknown-case"),
        pytest.param(["--case", "low-risk", "--inject-timeout", "pricing"], id="unknown-agent"),
    ],
)
def test_run_case_script_bad_arguments_exit_with_a_usage_error(
    tmp_path: Path, args: list[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        _run_case(tmp_path, *args, primary=FakeClient())

    assert exited.value.code == 2


def test_run_case_script_fallback_unset_first_line_says_fallback_off(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_case(tmp_path, "--case", "low-risk", primary=FakeClient(*COMPLETE_REPLIES))

    assert capsys.readouterr().out.splitlines()[0] == "fallback: off"


def test_run_case_script_fallback_on_first_line_names_the_fallback_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The primary answers every stage, so the fallback client is built but never called.
    monkeypatch.setenv("UNDERWRITING_FALLBACK", "1")
    monkeypatch.setenv("FALLBACK_BASE_URL", "https://fallback.invalid/v1")
    monkeypatch.setenv("FALLBACK_API_KEY", "fake")

    _run_case(tmp_path, "--case", "low-risk", primary=FakeClient(*COMPLETE_REPLIES))

    assert capsys.readouterr().out.splitlines()[0] == f"fallback: on ({FALLBACK_TEST_MODEL})"


def test_run_case_script_bad_fallback_flag_stops_naming_the_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An uncaught error: Python prints it and exits with status 1 before any case is run.
    monkeypatch.setenv("UNDERWRITING_FALLBACK", "yes")

    with pytest.raises(ValueError, match="UNDERWRITING_FALLBACK must be 0 or 1"):
        _run_case(tmp_path, "--case", "low-risk", primary=FakeClient())


# ---------- scripts/cost_report.py ----------


def test_cost_report_script_sample_traces_print_the_cost_analysis_report(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The committed analysis must be what the committed traces print, byte for byte.
    COST_REPORT.main([str(SAMPLE_TRACES)])

    assert capsys.readouterr().out == _cost_analysis_block()


def test_cost_report_script_one_file_reports_that_case_alone(
    capsys: pytest.CaptureFixture[str],
) -> None:
    COST_REPORT.main([str(SAMPLE_TRACES / "high-risk.jsonl")])

    assert _reported_cases(capsys.readouterr().out) == ["high-risk"]


def test_cost_report_script_directory_reports_every_trace_file_in_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.copy(SAMPLE_TRACES / "low-risk.jsonl", tmp_path)
    shutil.copy(SAMPLE_TRACES / "borderline.jsonl", tmp_path)

    COST_REPORT.main([str(tmp_path)])

    assert _reported_cases(capsys.readouterr().out) == ["borderline", "low-risk"]


def test_cost_report_script_empty_directory_exits_saying_no_trace_files_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        COST_REPORT.main([str(tmp_path)])

    assert exited.value.code == 2
    assert "no trace files found" in capsys.readouterr().err


def test_cost_report_script_empty_trace_file_exits_naming_it(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.touch()

    with pytest.raises(SystemExit) as exited:
        COST_REPORT.main([str(empty)])

    assert exited.value.code == f"cost_report: {empty}: no trace entries"


# ---------- scripts/mutation_check.py ----------


def test_mutation_check_current_source_has_no_stale_mutation() -> None:
    assert MUTATION_CHECK.stale(ROOT, MUTATION_CHECK.MUTATIONS) == []


def test_mutation_check_moved_text_is_reported_stale(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    moved = MUTATION_CHECK.Mutation("x is two", "a.py", "x = 2", "x = 3")

    found = MUTATION_CHECK.stale(tmp_path, [moved])

    assert found == ["STALE     x is two: old text found 0 times in a.py"]
