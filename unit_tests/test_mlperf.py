# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

import argparse
import array
import asyncio
import hashlib
import importlib
import io
import json
import subprocess
import sys
import threading
import time
from html import escape
from unittest.mock import MagicMock, patch

import pytest
import requests

from production_test_framework.agentx.power import GpuReading, GpuSample, PowerSummary
from production_test_framework.reporting import mlperf as report_mlperf
from production_test_framework.reporting.formatting import ReportFormat
from production_test_framework.reporting.report import Reporter
from production_test_framework.ssh import CommandResult
from production_test_framework.token_efficiency import Answer
from production_test_framework.workload import mlperf_workload
from production_test_framework.workload.harness import HarnessInstallError
from production_test_framework.workload.mlperf_workload import (
    BENCHMARKS,
    SUT_SCRIPT,
    DatasetFile,
    MlperfHarness,
    MlperfInstallError,
    MlperfResult,
    MlperfWorkload,
    Retries,
    SampleTime,
    parse_detail_log,
    parse_scores,
    read_sample_questions,
    read_sample_times,
    sut_timing,
    tokens_per_sample,
)
from production_test_framework.workload.workload import WorkloadResult, WorkloadStatus

DETAIL = {
    "result_validity": "VALID",
    "result_completed_tokens_per_second": 1929.14,
    "result_first_token_mean_latency_ns": 97292305,
    "result_first_token_99.00_percentile_latency_ns": 646000000,
    "result_min_duration_met": True,
    "early_stopping_met": True,
}

SUT_STATS = {
    "requests": 200,
    "errors": 2,
    "output_tokens": 25600,
    "samples": 13368,
    "error_messages": ["sample 7: Server disconnected"],
}

#: Scores at MLCommons' reference values, which every target accepts.
REFERENCE_SCORES = {
    "llama3.1-8b": {"rouge1": 38.7792, "rouge2": 15.9075, "rougeL": 24.4957, "rougeLsum": 35.793, "gen_len": 8167644},
    "llama2-70b": {"rouge1": 44.4312, "rouge2": 22.0352, "rougeL": 28.6162, "tokens_per_sample": 294.45},
    "deepseek-r1": {"exact_match": 81.3582, "tokens_per_sample": 3886.2274},
    "gpt-oss-120b": {"exact_match": 83.13, "tokens_per_sample": 9999},
}


def _write_accuracy_log(path, samples, repeat_first=False):
    rows = [{"qsl_idx": i, "data": bytes(4 * len(tokens)).hex()} for i, tokens in enumerate(samples)]
    path.write_text(json.dumps(rows + rows[:1] if repeat_first else rows), encoding="utf-8")


def _write_detail(path, entries):
    lines = ["not an MLLOG line", ":::MLLOG {broken"]
    lines += [f":::MLLOG {json.dumps({'key': key, 'value': value})}" for key, value in entries.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def harness(tmp_path):
    return MlperfHarness(root=tmp_path / "home")


def _workload(harness, tmp_path, benchmark="llama3.1-8b", model=None, mode="performance", **kwargs):
    return MlperfWorkload(
        harness=harness,
        benchmark=BENCHMARKS[benchmark],
        api_server="http://localhost:8080",
        model=model or BENCHMARKS[benchmark].reference_model,
        scenario="Server",
        mode=mode,
        run_dir=tmp_path / "run",
        sut_options={"max_concurrency": 256},
        loadgen_settings={"target_qps": 15},
        **kwargs,
    )


@pytest.fixture
def workload(harness, tmp_path):
    return _workload(harness, tmp_path)


@pytest.fixture
def report(tmp_path):
    return Reporter(tmp_path / "report.html", fmt=ReportFormat.HTML)


def _rendered(reporter):
    reporter.flush()
    return reporter.path.read_text(encoding="utf-8")


class TestMlperfHarness:
    def test_not_installed_without_a_marker(self, harness):
        assert harness.is_installed() is False

    def test_a_current_install_is_not_repeated(self, harness):
        harness.python.parent.mkdir(parents=True)
        harness.python.touch()
        harness.marker.write_text(json.dumps(harness._wanted()))
        with patch("production_test_framework.workload.harness.subprocess.run") as run:
            assert harness.install() is False
        run.assert_not_called()

    def test_a_failed_step_names_itself_and_its_output(self, harness):
        failed = subprocess.CompletedProcess([], 1, "", "fatal: repository not found")
        with (
            patch("production_test_framework.workload.harness.shutil.which", return_value="/usr/bin/uv"),
            patch("production_test_framework.workload.harness.subprocess.run", return_value=failed),
            pytest.raises(MlperfInstallError, match=r"(?s)MLPerf install could not clone .*repository not found"),
        ):
            harness.install()

    def test_its_install_error_is_the_shared_one(self):
        assert issubclass(MlperfInstallError, HarnessInstallError)

    def test_install_checks_out_every_reference_and_the_graders(self, harness):
        with (
            patch("production_test_framework.workload.harness.shutil.which", return_value="/usr/bin/uv"),
            patch.object(MlperfHarness, "_checkout") as checkout,
            patch.object(MlperfHarness, "_build_venv"),
            patch.object(MlperfHarness, "_finish_install"),
        ):
            assert harness.install() is True
        inference = checkout.call_args_list[0]
        assert inference.kwargs["sparse"] == sorted(b.reference_dir for b in BENCHMARKS.values())
        graders = [call.args[1] for call in checkout.call_args_list[1:]]
        assert [path.name for path in graders] == ["LiveCodeBench", "prm800k"]

    def test_an_existing_checkout_is_limited_to_every_sparse_path_again(self, harness, tmp_path):
        clone = tmp_path / "inference"
        (clone / ".git").mkdir(parents=True)
        with (
            patch.object(MlperfHarness, "_run_step") as step,
            patch("production_test_framework.workload.harness.subprocess.run") as run,
        ):
            run.return_value = subprocess.CompletedProcess([], 0)
            harness._checkout("repo", clone, "abc", sparse=["language/a", "language/b"])
        argvs = [call.args[1] for call in step.call_args_list]
        assert argvs[0][-4:] == ["sparse-checkout", "set", "language/a", "language/b"]
        assert argvs[1][-3:] == ["--quiet", "--detach", "abc"]
        assert not any("clone" in argv for argv in argvs)

    @staticmethod
    def _download(harness, dataset, chunks=(b"abc",), error=None):
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = list(chunks)
        get = MagicMock(side_effect=error) if error else MagicMock(return_value=response)
        with patch("production_test_framework.workload.mlperf_workload.requests.get", get):
            return harness.download_dataset(dataset)

    def test_a_download_with_its_md5_is_kept_and_not_repeated(self, harness):
        dataset = DatasetFile("bench/data.pkl", hashlib.md5(b"abc").hexdigest())
        assert self._download(harness, dataset) is True
        assert harness.dataset_path(dataset).read_bytes() == b"abc"
        assert self._download(harness, dataset) is False

    def test_a_download_with_the_wrong_md5_is_removed(self, harness):
        dataset = DatasetFile("bench/data.pkl", "0" * 32)
        with pytest.raises(MlperfInstallError, match="md5"):
            self._download(harness, dataset)
        assert list(harness.dataset_path(dataset).parent.iterdir()) == []

    def test_a_failed_download_leaves_no_partial_file(self, harness):
        dataset = DatasetFile("bench/data.pkl", "0" * 32)
        with pytest.raises(MlperfInstallError, match="could not download"):
            self._download(harness, dataset, error=requests.ConnectionError("refused"))
        assert list(harness.dataset_path(dataset).parent.iterdir()) == []

    def test_datasets_are_kept_under_their_storage_path(self, harness):
        dataset = BENCHMARKS["gpt-oss-120b"].accuracy_dataset
        assert harness.dataset_path(dataset) == harness.root / "datasets" / "gpt-oss_data/acc/acc_eval_ref.parquet"


class TestMlperfWorkload:
    def test_command_runs_the_sut_from_the_harness_venv(self, workload):
        argv = workload.build_command()
        assert argv[:2] == [str(workload.harness.python), str(SUT_SCRIPT)]
        assert SUT_SCRIPT.is_file()
        assert argv[argv.index("--scenario") + 1] == "Server"
        assert argv[argv.index("--max-concurrency") + 1] == "256"
        assert argv[argv.index("--lg-model-name") + 1] == "llama3_1-8b"
        assert json.loads(argv[argv.index("--generation") + 1])["max_tokens"] == 128
        assert (workload.run_dir / "benchmark_command.txt").read_text().strip() == " ".join(argv)

    def test_a_request_may_take_as_long_as_the_run(self, harness, tmp_path):
        workload = MlperfWorkload(
            harness=harness,
            benchmark=BENCHMARKS["gpt-oss-120b"],
            api_server="http://localhost:8080",
            model="Qwen/Qwen3-8B",
            scenario="Offline",
            mode="accuracy",
            run_dir=tmp_path / "run",
            timeout=57600,
        )
        argv = workload.build_command()
        assert argv[argv.index("--request-timeout") + 1] == "57600"

    def test_sut_options_set_their_own_request_timeout(self, harness, tmp_path):
        workload = _workload(harness, tmp_path)
        workload._sut_options["request_timeout"] = 600
        argv = workload.build_command()
        assert argv.count("--request-timeout") == 1
        assert argv[argv.index("--request-timeout") + 1] == "600"

    def test_the_reference_model_gets_the_dataset_token_ids(self, workload):
        argv = workload.build_command()
        assert workload.official
        assert argv[argv.index("--token-column") + 1] == "tok_input"
        assert "--chat-messages" not in argv

    def test_another_model_gets_chat_messages_and_is_not_official(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, model="Qwen/Qwen3-8B")
        argv = workload.build_command()
        assert not workload.official
        assert argv[argv.index("--chat-messages") + 1] == "llama3.1-8b"
        assert "--token-column" not in argv

    def test_accuracy_mode_uses_the_benchmark_accuracy_dataset_and_settings(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, benchmark="gpt-oss-120b", mode="accuracy")
        argv = workload.build_command()
        assert argv[argv.index("--dataset-path") + 1].endswith("acc/acc_eval_ref.parquet")
        assert json.loads(argv[argv.index("--generation") + 1])["max_tokens"] == 32768

    def test_loadgen_settings_go_into_user_conf(self, workload):
        workload.build_command()
        assert (workload.run_dir / "user.conf").read_text() == "llama3_1-8b.Server.target_qps = 15\n"

    def test_user_conf_uses_the_benchmark_loadgen_name(self, harness, tmp_path):
        assert _workload(harness, tmp_path, benchmark="deepseek-r1").user_conf_lines == [
            "deepseek-r1.Server.target_qps = 15"
        ]

    def test_parse_reads_loadgen_logs_and_sut_stats(self, workload):
        workload.run_dir.mkdir(parents=True)
        _write_detail(workload.run_dir / "mlperf_log_detail.txt", DETAIL)
        (workload.run_dir / "sut_stats.json").write_text(json.dumps(SUT_STATS))
        result = workload.parse_output(CommandResult(0, "LoadGen output", ""))
        assert result.validity == "VALID"
        assert result.error_rate == pytest.approx(0.01)
        assert workload.log_path.read_text() == "LoadGen output"

    def test_parse_without_logs_fails(self, workload):
        with pytest.raises(RuntimeError, match="no readable logs"):
            workload.parse_output(CommandResult(0, "", ""))

    def test_accuracy_runs_the_benchmark_evaluation_with_the_served_tokenizer(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, model="Qwen/Qwen3-8B", mode="accuracy")
        workload.run_dir.mkdir(parents=True)
        output = "{'rouge1': '30.1', 'rouge2': '10.0', 'rougeL': '20.0', 'rougeLsum': '28.0', 'gen_len': np.int64(5)}"
        with patch.object(workload, "_venv_run", return_value=subprocess.CompletedProcess([], 0, output, "")) as run:
            scores, error = workload._evaluate(13368)
        argv = run.call_args.args[0]
        assert argv[1] == "evaluation.py"
        assert argv[argv.index("--model-name") + 1] == "Qwen/Qwen3-8B"
        assert argv[argv.index("--total-sample-count") + 1] == "13368"
        assert run.call_args.kwargs["cwd"] == harness.inference_dir / "language/llama3.1-8b"
        assert (scores["rouge1"], error) == (30.1, "")

    def test_an_evaluation_that_prints_no_score_has_failed(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, benchmark="deepseek-r1", mode="accuracy")
        workload.run_dir.mkdir(parents=True)
        crashed = subprocess.CompletedProcess([], 0, "", "Traceback ...\nTypeError: list indices")
        with patch.object(workload, "_venv_run", return_value=crashed):
            _, error = workload._evaluate(4388)
        assert "eval_accuracy.py failed" in error and "TypeError" in error

    def test_an_evaluation_tied_to_the_reference_tokenizer_does_not_score_other_models(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, benchmark="deepseek-r1", model="Qwen/Qwen3-32B", mode="accuracy")
        with patch.object(workload, "_venv_run") as run:
            scores, error = workload._evaluate(4388)
        run.assert_not_called()
        assert scores == {} and "cannot score Qwen/Qwen3-32B" in error

    def test_tokens_per_sample_comes_from_the_log_when_not_printed(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, benchmark="gpt-oss-120b", mode="accuracy")
        workload.run_dir.mkdir(parents=True)
        _write_accuracy_log(workload.run_dir / "mlperf_log_accuracy.json", [[1, 2, 3], [4]])
        printed = subprocess.CompletedProcess([], 0, "'exact_match': 83.130", "")
        with patch.object(workload, "_venv_run", return_value=printed):
            scores, error = workload._evaluate(4395)
        assert scores == {"exact_match": 83.13, "tokens_per_sample": 2.0}
        assert error == ""

    def test_a_failed_run_saves_its_log(self, workload):
        with patch(
            "production_test_framework.workload.command_workload.run_cancellable_command",
            return_value=CommandResult(1, "", "boom"),
        ):
            with pytest.raises(RuntimeError, match="boom"):
                workload._run_command_sync()
        assert "boom" in workload.log_path.read_text()


def _write_sample_times(path, rows):
    columns = ["index", "issued", "sent", "first_token", "finished", "tokens", "failed"]
    path.write_text(json.dumps({"columns": columns, "rows": rows}), encoding="utf-8")


class TestSutTiming:
    def test_rates_span_the_first_issue_to_the_last_answer(self):
        timing = sut_timing(
            [
                SampleTime(0, 10.0, 10.0, None, 30.0, 100, False),
                SampleTime(1, 10.0, 12.0, None, 50.0, 300, False),
                SampleTime(2, 10.0, 14.0, None, 20.0, 0, True),
            ]
        )
        assert timing["result_samples_per_second"] == 3 / 40
        assert timing["result_completed_samples_per_sec"] == 2 / 40
        assert timing["result_tokens_per_second"] == timing["result_completed_tokens_per_second"] == 10.0
        assert timing["result_mean_latency_ns"] == 23_333e6
        assert timing["result_max_latency_ns"] == 40e9

    def test_no_samples(self):
        assert sut_timing([]) == {}


class TestSampleTimes:
    def test_reads_each_sample_by_index(self, tmp_path):
        path = tmp_path / "sample_times.json"
        _write_sample_times(path, [[3, 0.5, 1.0, None, 41.5, 900, False]])
        [(index, time)] = read_sample_times(path).items()
        assert index == 3
        assert time.seconds == 41.0

    @pytest.mark.parametrize("content", ["not json", '{"rows": []}', '{"columns": ["index"], "rows": [[1, 2]]}'])
    def test_unreadable_gives_none(self, tmp_path, content):
        path = tmp_path / "sample_times.json"
        path.write_text(content)
        assert read_sample_times(path) == {}

    def test_graded_answers_get_their_sample_times(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, benchmark="gpt-oss-120b", model="Qwen/Qwen3-8B", mode="accuracy")
        workload.run_dir.mkdir(parents=True)
        _write_detail(workload.run_dir / "mlperf_log_detail.txt", {})
        (workload.run_dir / "sut_stats.json").write_text(json.dumps({**SUT_STATS, "samples": 4395}))
        details = [
            {"qsl_idx": 0, "dataset": "aime25", "is_correct": True, "token_count": 10},
            {"qsl_idx": 1, "dataset": "aime25", "is_correct": False, "token_count": 20},
        ]
        (workload.run_dir / "accuracy.json").write_text(json.dumps({"detailed_results": details}))
        _write_sample_times(workload.run_dir / "sample_times.json", [[0, 0.0, 0.0, None, 12.5, 10, False]])
        (workload.run_dir / "sample_questions.json").write_text("[4, 4]")
        with patch.object(workload, "_evaluate", return_value=({"exact_match": 50.0}, "")):
            result = workload.parse_output(CommandResult(0, "", ""))
        assert result.answers == [
            Answer(0, "aime25", True, 10, 12.5, question=4),
            Answer(1, "aime25", False, 20, question=4),
        ]

    def test_min_correct_pct_defaults_to_every_repeat_and_is_checked(self, harness, tmp_path):
        assert _workload(harness, tmp_path).min_correct_pct == 100
        with pytest.raises(ValueError, match="min_correct_pct"):
            _workload(harness, tmp_path, min_correct_pct=0)

    def _graded_run(self, workload):
        workload.run_dir.mkdir(parents=True)
        _write_detail(workload.run_dir / "mlperf_log_detail.txt", {})
        (workload.run_dir / "sut_stats.json").write_text(json.dumps(SUT_STATS))
        details = [
            {"qsl_idx": index, "dataset": "gpqa_diamond", "is_correct": False, "token_count": 10} for index in (0, 1)
        ]
        (workload.run_dir / "accuracy.json").write_text(json.dumps({"detailed_results": details}))
        (workload.run_dir / "sample_questions.json").write_text("[0, 1]")
        workload._start_time = time.time()

    def _parse(self, workload, run):
        with (
            patch.object(workload, "_evaluate", return_value=({"exact_match": 0.0}, "")),
            patch.object(mlperf_workload, "run_cancellable_command", side_effect=run) as command,
        ):
            return workload.parse_output(CommandResult(0, "", "")), command

    def test_unsolved_questions_are_asked_again(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, "gpt-oss-120b", "Qwen/Qwen3-8B", "accuracy", max_retries=7)
        self._graded_run(workload)

        def run(argv, **_):
            row = [1, 1, 100.0, 104.0, 30, True, False]
            columns = ["sample", "question", "issued", "finished", "tokens", "correct", "failed"]
            content = {"started": 90.0, "ended": 110.0, "out_of_time": False, "regraded": {"0": True}}
            (workload.run_dir / "retries.json").write_text(json.dumps({**content, "columns": columns, "tries": [row]}))
            return CommandResult(0, "", "")

        result, command = self._parse(workload, run)
        argv = command.call_args.args[0]
        assert argv[argv.index("--max-retries") + 1] == "7"
        assert "--boxed-choices" in argv and "--chat-messages" in argv
        assert 7000 < command.call_args.kwargs["timeout"] < 7200
        assert result.answers == [
            Answer(0, "gpqa_diamond", True, 10, question=0),
            Answer(1, "gpqa_diamond", False, 10, question=1),
            Answer(1, "gpqa_diamond", True, 30, 4.0, question=1, retry=True),
        ]
        assert (result.retries.started, result.retries.ended, result.retries_error) == (90.0, 110.0, "")

    def test_the_reference_model_keeps_the_references_grades(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, "gpt-oss-120b", mode="accuracy")
        self._graded_run(workload)
        _, command = self._parse(workload, lambda *_, **__: CommandResult(1, "", "boom"))
        assert "--boxed-choices" not in command.call_args.args[0]

    def test_failed_retries_keep_the_answers_and_say_why(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, "gpt-oss-120b", "Qwen/Qwen3-8B", "accuracy")
        self._graded_run(workload)
        result, _ = self._parse(workload, lambda *_, **__: CommandResult(1, "", "boom"))
        assert len(result.answers) == 2 and result.retries is None
        assert "boom" in result.retries_error

    def test_retry_when_defaults_to_the_end_and_is_checked(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, "gpt-oss-120b", mode="accuracy")
        assert workload.retry_when == "end" and "--answers-log" not in workload.build_command()
        with pytest.raises(ValueError, match="retry_when must be one of end, first_pass"):
            _workload(harness, tmp_path, retry_when="sometimes")

    @pytest.mark.parametrize(
        "options", [{"max_retries": 0}, {"mode": "performance"}, {"benchmark": "deepseek-r1"}], ids=str
    )
    def test_first_pass_retries_need_graded_answers_and_a_limit(self, harness, tmp_path, options):
        options = {"benchmark": "gpt-oss-120b", "mode": "accuracy", **options}
        workload = _workload(harness, tmp_path, retry_when="first_pass", **options)
        assert "--answers-log" not in workload.build_command()

    def _run_first_pass(self, workload, first_pass, retries):
        def run(argv, *, cancel_event, **_):
            return (retries if "--follow" in argv else first_pass)(argv, cancel_event)

        with (
            patch.object(workload, "_evaluate", return_value=({"exact_match": 0.0}, "")),
            patch.object(mlperf_workload, "run_cancellable_command", side_effect=run),
            patch("production_test_framework.workload.command_workload.run_cancellable_command", side_effect=run),
        ):
            return workload._run_command_sync()

    def test_first_pass_retries_run_beside_loadgen(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, "gpt-oss-120b", mode="accuracy", retry_when="first_pass")
        self._graded_run(workload)
        retrying = threading.Event()
        logs = {}

        def first_pass(argv, _):
            assert retrying.wait(10), "the retries start before LoadGen's run is over"
            logs["written"] = argv[argv.index("--answers-log") + 1]
            return CommandResult(0, "", "")

        def retries(argv, _):
            logs["followed"] = argv[argv.index("--follow") + 1]
            retrying.set()
            columns = ["sample", "question", "issued", "finished", "tokens", "correct", "failed"]
            content = {"started": 1.0, "ended": 2.0, "out_of_time": False, "regraded": {"0": True}}
            tries = [[1, 1, 100.0, 104.0, 30, True, False]]
            (workload.run_dir / "retries.json").write_text(json.dumps({**content, "columns": columns, "tries": tries}))
            return CommandResult(0, "", "")

        result = self._run_first_pass(workload, first_pass, retries)
        assert logs["written"] == logs["followed"]
        assert result.retries.in_first_pass
        assert [(a.sample, a.correct, a.retry) for a in result.answers] == [
            (0, True, False),
            (1, False, False),
            (1, True, True),
        ]

    def test_a_failed_first_pass_ends_its_retries(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, "gpt-oss-120b", mode="accuracy", retry_when="first_pass")

        def retries(_, cancel_event):
            assert cancel_event.wait(10), "cancelled when LoadGen's run fails"
            return CommandResult(-1, "", "cancelled")

        with pytest.raises(RuntimeError, match="LoadGen crashed"):
            self._run_first_pass(workload, lambda *_: CommandResult(1, "", "LoadGen crashed"), retries)

    def test_failed_first_pass_retries_keep_the_result(self, harness, tmp_path):
        workload = _workload(harness, tmp_path, "gpt-oss-120b", mode="accuracy", retry_when="first_pass")
        self._graded_run(workload)
        result = self._run_first_pass(
            workload, lambda *_: CommandResult(0, "", ""), lambda *_: CommandResult(1, "", "boom")
        )
        assert len(result.answers) == 2 and "boom" in result.retries_error

    def test_no_retries_when_the_limit_is_0_or_time_is_up(self, harness, tmp_path):
        workload = _workload(harness, tmp_path / "a", "gpt-oss-120b", "Qwen/Qwen3-8B", "accuracy", max_retries=0)
        self._graded_run(workload)
        result, command = self._parse(workload, None)
        assert not command.called and result.retries_error == ""
        late = _workload(harness, tmp_path / "b", "gpt-oss-120b", "Qwen/Qwen3-8B", "accuracy")
        self._graded_run(late)
        late._start_time -= 7190
        result, command = self._parse(late, None)
        assert not command.called and "no time" in result.retries_error

    @pytest.mark.parametrize("content", ["not json", "3", '["a"]'])
    def test_unreadable_questions(self, tmp_path, content):
        path = tmp_path / "sample_questions.json"
        path.write_text(content)
        assert read_sample_questions(path) == {}


class TestMlperfParsing:
    def test_detail_log_keeps_the_last_value_of_each_key(self, tmp_path):
        path = tmp_path / "detail.txt"
        _write_detail(path, {"result_validity": "INVALID"})
        with path.open("a") as out:
            out.write(f":::MLLOG {json.dumps({'key': 'result_validity', 'value': 'VALID'})}\n")
        assert parse_detail_log(path) == {"result_validity": "VALID"}

    def test_scores_read_numpy_values(self):
        output = "{'rouge1': '38.79', 'rougeL': 24.5, 'gen_len': np.int64(8167644), 'gen_num': 13368}"
        assert parse_scores(output) == {"rouge1": 38.79, "rougeL": 24.5, "gen_len": 8167644.0, "gen_num": 13368.0}

    def test_scores_read_the_reasoning_evaluations(self):
        output = "Results\n{'exact_match': 81.4, 'tokens_per_sample': 3880.5, 'num-samples': 4388}"
        assert parse_scores(output) == {"exact_match": 81.4, "tokens_per_sample": 3880.5}

    @pytest.mark.parametrize("name", sorted(BENCHMARKS))
    def test_reference_scores_meet_the_targets(self, name):
        assert BENCHMARKS[name].accuracy_problems(REFERENCE_SCORES[name]) == []

    def test_low_scores_and_length_are_named(self):
        scores = {**REFERENCE_SCORES["llama3.1-8b"], "rouge1": 30.0, "gen_len": 1}
        problems = BENCHMARKS["llama3.1-8b"].accuracy_problems(scores)
        assert [problem.split()[0] for problem in problems] == ["rouge1", "gen_len"]

    def test_too_many_tokens_per_sample_is_named(self):
        scores = {**REFERENCE_SCORES["gpt-oss-120b"], "tokens_per_sample": 12000}
        assert BENCHMARKS["gpt-oss-120b"].accuracy_problems(scores) == ["tokens_per_sample 12000 > 10998.9"]

    def test_a_missing_score_is_named(self):
        assert BENCHMARKS["deepseek-r1"].accuracy_problems({}) == [
            "exact_match was not reported",
            "tokens_per_sample was not reported",
        ]

    def test_tokens_per_sample_counts_each_sample_once(self, tmp_path):
        path = tmp_path / "accuracy.json"
        _write_accuracy_log(path, [[1, 2], [3, 4, 5, 6]], repeat_first=True)
        assert tokens_per_sample(path) == 3.0

    @pytest.mark.parametrize("name", sorted(BENCHMARKS))
    def test_every_benchmark_context_holds_its_minimum(self, name):
        benchmark = BENCHMARKS[name]
        assert benchmark.max_model_len >= benchmark.min_context_tokens
        assert benchmark.generation_for("accuracy")["max_tokens"] < benchmark.min_context_tokens

    def test_invalid_reason_names_the_checks_not_met(self, tmp_path):
        result = MlperfResult(tmp_path, "performance", {"result_min_duration_met": False}, "", {})
        assert result.invalid_reason == "not met: result_min_duration_met"


class TestReportMlperf:
    def test_configuration_shows_the_flags_and_user_conf(self, report, workload):
        report.start_test("t.py::a")
        report_mlperf.report_mlperf_configuration(report, workload, [["profile", "example-host"]])
        html = _rendered(report)
        assert "--max-concurrency 256" in html
        assert "llama3_1-8b.Server.target_qps = 15" in html
        assert "llama3.1-8b (MLPerf Inference v6.1)" in html
        assert "yes: meta-llama/Llama-3.1-8B-Instruct is the reference model" in html
        assert "example-host" in html

    def test_configuration_bundles_the_run_dir(self, report, workload):
        report_mlperf.report_mlperf_configuration(report, workload, [])
        assert [attachment.path for attachment in report._attachments] == [workload.run_dir]

    def test_configuration_says_another_model_is_not_an_mlperf_result(self, report, harness, tmp_path):
        report.start_test("t.py::a")
        report_mlperf.report_mlperf_configuration(report, _workload(harness, tmp_path, model="Qwen/Qwen3-8B"), [])
        assert "no: the reference model is meta-llama/Llama-3.1-8B-Instruct" in _rendered(report)

    def test_result_shows_latencies_in_ms_failed_requests_and_power(self, report, workload, tmp_path):
        result = MlperfResult(tmp_path, "performance", DETAIL, "summary text", SUT_STATS)
        power = PowerSummary(samples=3, gpu_count=8, gpu_avg_w=200.0)
        report.start_test("t.py::a")
        report_mlperf.report_mlperf_result(
            report, workload, WorkloadResult(0.0, 60.0, result, WorkloadStatus.COMPLETED), power, False
        )
        html = _rendered(report)
        assert "97.2923" in html
        assert "646" in html
        assert "1,929.1" in html
        assert "Request failed: sample 7: Server disconnected" in html
        assert "Measured power" in html
        assert "summary text" in html

    def test_power_leaves_out_the_grading(self, report, workload, tmp_path):
        timeline = [GpuSample(s, (GpuReading(0, w),)) for s, w in ((0.0, 360.0), (10.0, 360.0), (500.0, 7.0))]
        result = MlperfResult(tmp_path, "accuracy", {}, "", {"requests": 1}, inference_ended=1020.0)
        report.start_test("t.py::a")
        report_mlperf.report_mlperf_result(
            report,
            workload,
            WorkloadResult(0.0, 60.0, result, WorkloadStatus.COMPLETED),
            PowerSummary(timeline=timeline, started=1000.0),
            False,
        )
        html = _rendered(report)
        assert "total GPU energy of the run" in html and escape(report_mlperf.GRADING_NOTE) in html
        assert ">10.0<" in html, "the window ends with inference"

    def test_power_covers_the_retries_but_not_the_grading_before(self, report, workload, tmp_path):
        watts = ((0.0, 360.0), (10.0, 360.0), (50.0, 7.0), (100.0, 360.0), (110.0, 360.0), (120.0, 7.0))
        timeline = [GpuSample(s, (GpuReading(0, w),)) for s, w in watts]
        retries = Retries(1100.0, 1110.0, True, 2, (), {0: True})
        result = MlperfResult(tmp_path, "accuracy", {}, "", {"requests": 1}, inference_ended=1010.0, retries=retries)
        report.start_test("t.py::a")
        report_mlperf.report_mlperf_result(
            report,
            workload,
            WorkloadResult(0.0, 60.0, result, WorkloadStatus.COMPLETED),
            PowerSummary(timeline=timeline, started=1000.0),
            False,
        )
        html = _rendered(report)
        assert "<td>sampling window</td><td class='num'>20.0</td>" in html
        assert "raise timeout" in html and "asking questions again: 2" in html
        assert "last boxed letter" in html

    def test_first_pass_retries_leave_no_gap_and_say_what_they_change(self, report, harness, tmp_path):
        timeline = [GpuSample(s, (GpuReading(0, 360.0),)) for s in (0.0, 10.0, 20.0, 30.0)]
        retries = Retries(1001.0, 1020.0, False, 0, (), {0: True}, in_first_pass=True)
        result = MlperfResult(tmp_path, "accuracy", {}, "", {"requests": 1}, inference_ended=1010.0, retries=retries)
        workload = _workload(harness, tmp_path, "gpt-oss-120b", mode="accuracy", retry_when="first_pass")
        report.start_test("t.py::a")
        report_mlperf.report_mlperf_configuration(report, workload, [])
        report_mlperf.report_mlperf_result(
            report,
            workload,
            WorkloadResult(0.0, 60.0, result, WorkloadStatus.COMPLETED),
            PowerSummary(timeline=timeline, started=1000.0),
            False,
        )
        html = _rendered(report)
        assert "<td>sampling window</td><td class='num'>20.0</td>" in html
        assert escape(report_mlperf.FIRST_PASS_NOTE) in html and escape(report_mlperf.GRADING_NOTE) not in html
        assert "last boxed letter" not in html
        assert "during LoadGen" in html

    def test_an_accuracy_run_shows_sut_timing_and_marks_what_was_not_timed(self, report, workload, tmp_path):
        times = {
            0: SampleTime(0, 0.0, 0.0, None, 40.0, 100, False),
            1: SampleTime(1, 0.0, 0.0, None, 80.0, 300, False),
        }
        result = MlperfResult(tmp_path, "accuracy", {}, "", {"requests": 2}, sample_times=times)
        report.start_test("t.py::a")
        report_mlperf.report_mlperf_result(
            report, workload, WorkloadResult(0.0, 60.0, result, WorkloadStatus.COMPLETED), None, False
        )
        html = _rendered(report)
        assert "<td>samples per second</td><td class='num'>0.025</td>" in html
        assert "<td>tokens per second</td><td class='num'>5.0</td>" in html
        assert "<td>latency max</td><td class='num'>80,000</td>" in html
        assert "<td>TTFT mean</td><td class='num'>accuracy run (not timed by LoadGen)</td><td></td>" in html
        assert "<td>result</td><td class='num'>accuracy run (not timed by LoadGen)</td>" in html
        assert "sample_times.json" in html

    def test_a_performance_run_leaves_missing_results_as_a_dash(self, report, workload, tmp_path):
        result = MlperfResult(tmp_path, "performance", {}, "", {"requests": 2})
        report.start_test("t.py::a")
        report_mlperf.report_mlperf_result(
            report, workload, WorkloadResult(0.0, 60.0, result, WorkloadStatus.COMPLETED), None, False
        )
        html = _rendered(report)
        assert "<td>TTFT mean</td><td class='num'>-</td>" in html
        assert "not timed by LoadGen" not in html

    def test_a_failed_run_reports_its_output(self, report, workload):
        report.start_test("t.py::a")
        report_mlperf.report_mlperf_result(
            report, workload, WorkloadResult(0.0, 1.0, "LoadGen crashed", WorkloadStatus.ERROR), None, False
        )
        html = _rendered(report)
        assert "Workload output -- MLPerf (error)" in html
        assert "LoadGen crashed" in html


@pytest.fixture
def sut():
    """mlperf_sut_openai, imported with stand-ins for the modules only the harness venv has."""
    name = "production_test_framework.workload.mlperf_sut_openai"
    stand_ins = {module: MagicMock() for module in ("mlperf_loadgen", "aiohttp", "numpy", "pandas")}
    with patch.dict(sys.modules, stand_ins):
        sys.modules.pop(name, None)
        yield importlib.import_module(name)
    sys.modules.pop(name, None)


@pytest.fixture
def retry(sut):
    """mlperf_retry_openai, imported as the harness venv does, beside mlperf_sut_openai."""
    name = "production_test_framework.workload.mlperf_retry_openai"
    with patch.dict(sys.modules, {"mlperf_sut_openai": sut, "aiohttp": MagicMock()}):
        sys.modules.pop(name, None)
        yield importlib.import_module(name)
    sys.modules.pop(name, None)


class TestRetry:
    def test_unsolved_questions_are_those_no_repeat_answers(self, retry):
        grades = [(3, False), (0, False), (1, True), (2, False)]
        answers = [{"qsl_idx": sample, "is_correct": correct} for sample, correct in grades]
        assert retry.unsolved_questions(answers, [5, 5, 6, 6]) == {6: [2, 3]}

    @pytest.mark.parametrize(
        ("text", "choice"),
        [
            (r"so \boxed{B} ... \boxed{C}", "C"),
            (r"\boxed{\text{A}}", "A"),
            (r"\boxed{ (D) }", "D"),
            (r"speed \boxed{0.14c}, option \boxed{B}, energy \boxed{5.96 m c^2}", "B"),
            ("the answer is A", None),
        ],
    )
    def test_boxed_choice_is_the_last_letter_boxed(self, retry, text, choice):
        assert retry.boxed_choice(text) == choice

    def test_regrades_only_boxed_multiple_choice_answers(self, retry):
        def entry(sample, token):
            return {"qsl_idx": sample, "data": array.array("i", [token]).tobytes().hex()}

        texts = {1: r"\boxed{A}", 2: r"\boxed{B}", 3: "A"}
        answers = [{"qsl_idx": i, "dataset": d} for i, d in enumerate(["gpqa_diamond"] * 3 + ["aime25"])]
        log = [entry(0, 1), entry(1, 2), entry(2, 3), entry(3, 1)]
        assert retry.regraded_choices(answers, log, ["A"] * 4, lambda ids: texts[ids[0]]) == {0: True, 1: False}

    def _solve(self, retry, right_at, retries, fail_at=()):
        asked, tries = [], []

        async def ask(sample):
            asked.append(sample)
            if len(asked) in fail_at:
                raise RuntimeError("HTTP 500")
            return 10, str(len(asked))

        async def correct(sample, text):
            return int(text) == right_at

        asyncio.run(retry.solve(4, [7, 8], retries, ask, correct, tries))
        return asked, [(row[0], row[5], row[6]) for row in tries]

    def test_asks_until_correct_taking_the_repeats_in_turn(self, retry):
        asked, tries = self._solve(retry, right_at=3, retries=20)
        assert asked == [7, 8, 7]
        assert tries == [(7, False, False), (8, False, False), (7, True, False)]

    def test_gives_up_after_its_retries_a_failed_request_being_one(self, retry):
        asked, tries = self._solve(retry, right_at=0, retries=3, fail_at=(2,))
        assert len(asked) == 3
        assert tries == [(7, False, False), (8, False, True), (7, False, False)]

    def test_follows_a_run_retrying_a_question_once_all_its_repeats_are_wrong(self, retry, tmp_path):
        log = tmp_path / "answers.jsonl"
        retry.FOLLOW_INTERVAL = 0.001
        grades, retried = {}, []

        async def correct(sample, tokens):
            return tokens == [1]

        async def again(question, samples):
            retried.append((question, samples))

        async def write():
            await asyncio.sleep(0.01)
            with log.open("w") as out:
                for sample, tokens in ((0, [0]), (3, [1]), (2, []), (1, [0]), (4, [0])):
                    line = json.dumps({"sample": sample, "tokens": tokens}) + "\n"
                    for part in (line[:9], line[9:]):
                        out.write(part)
                        out.flush()
                        await asyncio.sleep(0.005)
                    if sample == 1:
                        assert retried == [(7, [0, 1])], "before the run is over"

        async def run():
            await asyncio.gather(retry.follow(log, [7, 7, 8, 8, 9], correct, again, grades), write())

        asyncio.run(asyncio.wait_for(run(), 20))
        assert grades == {0: False, 1: False, 2: False, 3: True, 4: False}
        assert retried == [(7, [0, 1]), (9, [4])]


class TestSutChatMessages:
    def test_every_benchmark_has_chat_messages(self, sut):
        assert sorted(sut.CHAT_MESSAGES) == sorted(BENCHMARKS)

    def test_llama3_1_8b_fills_its_instruction(self, sut):
        row = {"instruction": {"llama": "Summarize:\n{input}"}, "input": "an article"}
        assert sut.llama3_1_8b_messages(row) == [{"role": "user", "content": "Summarize:\nan article"}]

    def test_llama2_70b_keeps_its_system_prompt_when_it_has_one(self, sut):
        assert sut.llama2_70b_messages({"system_prompt": "", "question": "q"}) == [{"role": "user", "content": "q"}]
        assert sut.llama2_70b_messages({"system_prompt": "s", "question": "q"})[0] == {"role": "system", "content": "s"}

    def test_gpt_oss_takes_its_instructions_out_of_the_harmony_prompt(self, sut):
        harmony = "<|start|>developer<|message|># Instructions\n\nSummarize papers.<|end|><|start|>user<|message|>x"
        messages = sut.gpt_oss_120b_messages({"text_input": harmony, "prompt": "a paper"})
        assert messages == [{"role": "system", "content": "Summarize papers."}, {"role": "user", "content": "a paper"}]

    def test_gpt_oss_accuracy_rows_keep_their_original_messages(self, sut):
        row = {"original_messages": [{"role": "user", "content": "solve", "extra": 1}], "text_input": "x"}
        assert sut.gpt_oss_120b_messages(row) == [{"role": "user", "content": "solve"}]


class _Response:
    """An aiohttp response stand-in: a JSON body, or the lines of a streamed one."""

    def __init__(self, status=200, body=None, lines=()):
        self.status = status
        self._body = body
        self._lines = lines

    async def json(self):
        return self._body

    async def text(self):
        return "server error"

    @property
    def content(self):
        async def lines():
            for line in self._lines:
                yield line.encode()

        return lines()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _streamed(*token_ids):
    return [f"data: {json.dumps({'choices': [{'token_ids': [token]}]})}\n" for token in token_ids] + ["data: [DONE]\n"]


class TestSutQueries:
    @staticmethod
    def _query(sut, response, scenario="Offline", answers_log=None):
        args = argparse.Namespace(
            chat_messages=None,
            api_server="http://localhost:8080",
            model="m",
            generation="{}",
            scenario=scenario,
            request_timeout=60.0,
            max_concurrency=1,
        )
        openai_sut = sut.OpenAiSut(args, prompts=[[1, 2, 3]])
        openai_sut.loop.close()
        openai_sut.session = MagicMock()
        openai_sut.session.post.return_value = response
        openai_sut.answers_log = answers_log
        calls = []

        async def run():
            openai_sut.slots = asyncio.Semaphore(1)
            await openai_sut._query(7, 0, 1.5)

        with patch.object(sut, "respond", lambda callback, *rest, **kw: calls.append((callback, *rest, kw))):
            asyncio.run(run())
        return openai_sut, calls

    def test_repeats_share_a_question_whatever_the_order_of_their_options(self, sut):
        first = "Which one?\n\n(A) 10 eV\n(B) 20 eV\n\nAnswer 'A' or 'B'."
        shuffled = "Which one?\n\n(A) 20 eV\n(B) 10 eV\n\nAnswer 'A' or 'B'."
        other = "Which one?\n\n(A) 20 eV\n(B) 30 eV\n\nAnswer 'A' or 'B'."
        assert sut.question_ids(["g", "g", "g", "h"], [first, shuffled, other, first]) == [0, 0, 1, 2]

    def test_output_token_ids_prefers_token_ids_then_logprobs(self, sut):
        assert sut.output_token_ids({"token_ids": [5, 6]}) == [5, 6]
        assert sut.output_token_ids({"logprobs": {"tokens": ["token_id:9", "token_id:10"]}}) == [9, 10]
        assert sut.output_token_ids({}) == []

    def test_offline_answers_with_every_token(self, sut):
        openai_sut, calls = self._query(sut, _Response(body={"choices": [{"token_ids": [4, 5, 6]}]}))
        assert calls == [(sut.lg.QuerySamplesComplete, 7, [4, 5, 6], {"n_tokens": 3})]
        assert openai_sut.stats == {"requests": 1, "errors": 0, "output_tokens": 3, "error_messages": []}

    def test_streaming_reports_the_first_token_once(self, sut):
        _, calls = self._query(sut, _Response(lines=_streamed(4, 5, 6)), scenario="Server")
        assert calls == [
            (sut.lg.FirstTokenComplete, 7, [4], {}),
            (sut.lg.QuerySamplesComplete, 7, [4, 5, 6], {"n_tokens": 3}),
        ]

    def test_a_failed_request_is_counted_and_still_answered(self, sut):
        openai_sut, calls = self._query(sut, _Response(status=500), scenario="Server")
        assert calls == [(sut.lg.FirstTokenComplete, 7, [], {}), (sut.lg.QuerySamplesComplete, 7, [], {"n_tokens": 0})]
        assert openai_sut.stats["errors"] == 1
        assert openai_sut.stats["error_messages"] == ["sample 0: RuntimeError: HTTP 500: server error"]

    def test_a_response_without_tokens_is_an_error(self, sut):
        openai_sut, _ = self._query(sut, _Response(body={"choices": [{"token_ids": []}]}))
        assert openai_sut.stats["error_messages"] == ["sample 0: RuntimeError: the server returned no token ids"]

    def test_offline_records_the_sample_times_without_a_first_token(self, sut):
        openai_sut, _ = self._query(sut, _Response(body={"choices": [{"token_ids": [4, 5, 6]}]}))
        [(index, issued, sent, first_token, finished, tokens, failed)] = openai_sut.sample_times
        assert (index, issued, first_token, tokens, failed) == (0, 1.5, None, 3, False)
        assert sent <= finished

    def test_writes_each_answer_as_it_finishes_a_failed_one_empty(self, sut):
        log = io.StringIO()
        self._query(sut, _Response(body={"choices": [{"token_ids": [4, 5, 6]}]}), answers_log=log)
        self._query(sut, _Response(status=500), answers_log=log)
        assert [json.loads(line) for line in log.getvalue().splitlines()] == [
            {"sample": 0, "tokens": [4, 5, 6]},
            {"sample": 0, "tokens": []},
        ]

    def test_streaming_records_the_first_token_time(self, sut):
        openai_sut, _ = self._query(sut, _Response(lines=_streamed(4, 5, 6)), scenario="Server")
        [row] = openai_sut.sample_times
        assert row[2] <= row[3] <= row[4]

    def test_a_failed_request_is_recorded_as_failed(self, sut):
        openai_sut, _ = self._query(sut, _Response(status=500), scenario="Server")
        assert openai_sut.sample_times[0][5:] == [0, True]

    def test_sample_time_columns_match_sample_time(self, sut):
        assert sut.SAMPLE_TIME_COLUMNS == list(SampleTime.__dataclass_fields__)
