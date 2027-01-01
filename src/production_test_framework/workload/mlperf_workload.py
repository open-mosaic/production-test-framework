# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
MLPerf Inference's LLM benchmarks (:data:`BENCHMARKS`), run with MLCommons' LoadGen against an
already-running OpenAI-compatible server, and scored the way MLCommons scores them: LoadGen's own
result and validity, and in accuracy mode the reference's evaluation script.

The reference implementations run the model in the benchmark's own process, so the requests go
through mlperf_sut_openai.py instead, a SUT beside this module that sends each benchmark's
prompts and generation settings to the server. LoadGen and the reference checkout are pinned and
run from a venv of their own (:class:`MlperfHarness`), as AgentX's harness is.

A model other than a benchmark's reference model can be served too: its prompts then go as chat
messages, for the server to apply that model's own template, and the run is not an MLPerf result.
"""

import hashlib
import json
import re
import statistics
import subprocess
import threading
import time
from collections.abc import Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

import requests

from production_test_framework.helper import run_cancellable_command
from production_test_framework.ssh import CommandResult
from production_test_framework.token_efficiency import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_MIN_CORRECT_PCT,
    Answer,
    check_max_retries,
    check_min_correct_pct,
    read_graded_answers,
)
from production_test_framework.workload.harness import (
    HarnessInstallError,
    HarnessWorkload,
    VenvHarness,
    tail,
    venv_environ,
)
from production_test_framework.workload.inferencex_workload import benchmark_option_argv

__all__ = [
    "BENCHMARKS",
    "DEFAULT_BENCHMARK",
    "DEFAULT_MLPERF_HOME",
    "DETAIL_LOG",
    "INFERENCE_REF",
    "LOADGEN_VERSION",
    "MLPERF_ROUND",
    "AccuracyTarget",
    "Benchmark",
    "DatasetFile",
    "MlperfHarness",
    "MlperfInstallError",
    "MlperfResult",
    "MlperfWorkload",
    "Retries",
    "SampleTime",
    "parse_detail_log",
    "parse_scores",
    "read_retries",
    "read_sample_questions",
    "read_sample_times",
    "sut_timing",
]

INFERENCE_REPO = "https://github.com/mlcommons/inference.git"
INFERENCE_REF = "3fbc329939999c13d0a7b5e67fb2092287e06047"
#: The LoadGen release at INFERENCE_REF (loadgen/VERSION.txt); its mlperf.conf is built in.
LOADGEN_VERSION = "6.0.17"
#: The submission round INFERENCE_REF's checker validates, whose targets :data:`BENCHMARKS` carries.
MLPERF_ROUND = "v6.1"

DEFAULT_MLPERF_HOME = Path("~/.cache/mlperf").expanduser()
DATASET_BASE_URL = "https://inference.mlcommons-storage.org"

PYTHON_VERSION = "3.11"
SUT_REQUIREMENTS = (f"mlcommons-loadgen=={LOADGEN_VERSION}", "aiohttp", "numpy", "pandas", "pyarrow")
#: What the reference evaluations import, at their requirements' pins where they have them.
ACCURACY_REQUIREMENTS = (
    "transformers==4.46.2",
    "datasets==2.21.0",
    "evaluate==0.4.0",
    "nltk==3.8.1",
    "rouge-score==0.1.2",
    "absl-py==1.4.0",
    "sentencepiece==0.2.0",
    "pylatexenc",
    "pebble",
    # LiveCodeBench imports HUMAN_PROMPT, which later releases dropped.
    "anthropic==0.72.0",
)
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"

#: The reasoning benchmarks' graders: git submodules of mlcommons/inference, as (repo, commit, path).
GRADERS = (
    (
        "https://github.com/LiveCodeBench/LiveCodeBench.git",
        "b1e7cab44d610bbc2e10d36d270cd0c89c600492",
        "language/deepseek-r1/submodules/LiveCodeBench",
    ),
    (
        "https://github.com/openai/prm800k.git",
        "7ecc794703b2877f63226f2477a49b34f9b25163",
        "language/deepseek-r1/submodules/prm800k",
    ),
)


@dataclass(frozen=True)
class DatasetFile:
    """One file of a benchmark's dataset on MLCommons' storage, with the md5 their r2-downloader checks."""

    path: str
    md5: str

    @property
    def url(self) -> str:
        return f"{DATASET_BASE_URL}/{self.path}"

    @property
    def name(self) -> str:
        return self.path.rpartition("/")[2]


@dataclass(frozen=True)
class AccuracyTarget:
    """MLCommons' bound on one score the reference evaluation prints: at least *minimum*, at most *maximum*."""

    score: str
    minimum: float | None = None
    maximum: float | None = None

    def problem(self, scores: Mapping[str, float]) -> str | None:
        """Why *scores* miss this target, or None when they meet it."""
        value = scores.get(self.score)
        if value is None:
            return f"{self.score} was not reported"
        if self.minimum is not None and value < self.minimum:
            return f"{self.score} {value:g} < {self.minimum:g}"
        if self.maximum is not None and value > self.maximum:
            return f"{self.score} {value:g} > {self.maximum:g}"
        return None


def _within(score: str, reference: float, fraction: float) -> AccuracyTarget:
    return AccuracyTarget(score, reference * (1 - fraction), reference * (1 + fraction))


@dataclass(frozen=True)
class Benchmark:
    """
    One MLPerf LLM benchmark: its reference model, dataset, generation settings and accuracy targets.

    *evaluation* is the reference's scoring command after the venv's python, run in
    *reference_dir*, with ``{log}``, ``{dataset}``, ``{tokenizer}``, ``{count}`` and ``{run_dir}``
    filled in. *scores_any_tokenizer* is False when it decodes with the reference model's tokenizer
    whatever model was served, so only the reference model's accuracy runs can be scored.
    *graded_answers* names the file in the run directory where the evaluation grades each answer.
    """

    name: str
    loadgen_name: str
    reference_dir: str
    reference_model: str
    dataset: DatasetFile
    token_column: str
    generation: Mapping[str, Any]
    #: The longest prompt plus the most tokens generated; the served context must hold it.
    min_context_tokens: int
    #: The context vLLM is started with when the profile sets none.
    max_model_len: int
    evaluation: tuple[str, ...]
    targets: tuple[AccuracyTarget, ...]
    accuracy_dataset: DatasetFile | None = None
    accuracy_generation: Mapping[str, Any] = field(default_factory=dict)
    scores_any_tokenizer: bool = True
    graders: bool = False
    graded_answers: str | None = None

    def dataset_for(self, mode: str) -> DatasetFile:
        return self.accuracy_dataset if mode == "accuracy" and self.accuracy_dataset else self.dataset

    def generation_for(self, mode: str) -> dict[str, Any]:
        return {**self.generation, **(self.accuracy_generation if mode == "accuracy" else {})}

    def accuracy_problems(self, scores: Mapping[str, float]) -> list[str]:
        """Where *scores* miss MLCommons' accuracy targets; empty when they meet them all."""
        return [problem for target in self.targets if (problem := target.problem(scores))]


BENCHMARKS: dict[str, Benchmark] = {
    benchmark.name: benchmark
    for benchmark in (
        Benchmark(
            name="llama3.1-8b",
            loadgen_name="llama3_1-8b",
            reference_dir="language/llama3.1-8b",
            reference_model="meta-llama/Llama-3.1-8B-Instruct",
            dataset=DatasetFile("llama3.1_8b/datasets/cnn_eval.json", "c41c613c17794d117899fdcdeeadbe3c"),
            token_column="tok_input",
            generation={"temperature": 0.0, "top_p": 1.0, "top_k": 1, "seed": 42, "max_tokens": 128, "min_tokens": 1},
            # The longest prompt (2540 tokens) plus the 128 generated.
            min_context_tokens=2668,
            max_model_len=8192,
            evaluation=(
                "evaluation.py",
                "--mlperf-accuracy-file",
                "{log}",
                "--dataset-file",
                "{dataset}",
                "--dtype",
                "int32",
                "--model-name",
                "{tokenizer}",
                "--total-sample-count",
                "{count}",
            ),  # fmt: skip
            targets=(
                AccuracyTarget("rouge1", 38.7792 * 0.99),
                AccuracyTarget("rouge2", 15.9075 * 0.99),
                AccuracyTarget("rougeL", 24.4957 * 0.99),
                AccuracyTarget("rougeLsum", 35.793 * 0.99),
                _within("gen_len", 8167644, 0.10),
            ),
        ),
        Benchmark(
            name="llama2-70b",
            loadgen_name="llama2-70b",
            reference_dir="language/llama2-70b",
            reference_model="meta-llama/Llama-2-70b-chat-hf",
            dataset=DatasetFile(
                "open_orca/open_orca_gpt4_tokenized_llama.sampled_24576.pkl.gz", "c247a315b9328365f66d2c2585b35cd4"
            ),
            token_column="tok_input",
            generation={"temperature": 0.0, "max_tokens": 1024, "min_tokens": 1},
            # The longest prompt (1021 tokens) plus 1024 generated.
            min_context_tokens=2045,
            max_model_len=4096,
            evaluation=(
                "evaluate-accuracy.py",
                "--checkpoint-path",
                "{tokenizer}",
                "--mlperf-accuracy-file",
                "{log}",
                "--dataset-file",
                "{dataset}",
                "--dtype",
                "int32",
            ),  # fmt: skip
            # The 99.9% variant: MLPerf v6.1 dropped the 99% one.
            targets=(
                AccuracyTarget("rouge1", 44.4312 * 0.999),
                AccuracyTarget("rouge2", 22.0352 * 0.999),
                AccuracyTarget("rougeL", 28.6162 * 0.999),
                _within("tokens_per_sample", 294.45, 0.10),
            ),
        ),
        Benchmark(
            name="deepseek-r1",
            loadgen_name="deepseek-r1",
            reference_dir="language/deepseek-r1",
            reference_model="deepseek-ai/DeepSeek-R1",
            dataset=DatasetFile(
                "deepseek_r1/datasets/mlperf_deepseek_r1_dataset_4388_fp8_eval.pkl", "994a30e4787831b8c8f6e44da7de67fe"
            ),
            token_column="tok_input",
            generation={"temperature": 0.0, "top_p": 1.0, "seed": 42, "max_tokens": 20000},
            # The longest prompt (3140 tokens) plus 20000 generated.
            min_context_tokens=23140,
            max_model_len=24576,
            evaluation=(
                "eval_accuracy.py",
                "--input-file",
                "{log}",
                "--dataset-file",
                "{dataset}",
                "--output-file",
                "{run_dir}/evaluated.pkl",
            ),  # fmt: skip
            targets=(AccuracyTarget("exact_match", 81.3582 * 0.99), _within("tokens_per_sample", 3886.2274, 0.10)),
            scores_any_tokenizer=False,
            graders=True,
        ),
        Benchmark(
            name="gpt-oss-120b",
            loadgen_name="gpt-oss-120b",
            reference_dir="language/gpt-oss-120b",
            reference_model="openai/gpt-oss-120b",
            dataset=DatasetFile("gpt-oss_data/perf/perf_eval_ref.parquet", "e4cd6cef6dd975f3e50c85b3279b358b"),
            accuracy_dataset=DatasetFile("gpt-oss_data/acc/acc_eval_ref.parquet", "29d35424fc8d31461e73a7766446480e"),
            token_column="input_tokens",
            generation={"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_tokens": 10240},
            accuracy_generation={"max_tokens": 32768},
            # The longest accuracy prompt (2871 tokens) plus 32768 generated; performance's is 15330 + 10240.
            min_context_tokens=35639,
            max_model_len=36864,
            evaluation=(
                "eval_mlperf_accuracy.py",
                "--mlperf-log",
                "{log}",
                "--reference-data",
                "{dataset}",
                "--tokenizer",
                "{tokenizer}",
                "--output-file",
                "{run_dir}/accuracy.json",
                "--verbose",
            ),  # fmt: skip
            targets=(
                AccuracyTarget("exact_match", 83.13 * 0.99),
                AccuracyTarget("tokens_per_sample", maximum=9999 * 1.1),
            ),
            graders=True,
            graded_answers="accuracy.json",
        ),
    )
}
DEFAULT_BENCHMARK = "llama3.1-8b"

#: LoadGen's checks of a performance run, in its detail log; a run meeting all of them is VALID.
VALIDITY_CHECKS = (
    "result_min_duration_met",
    "result_min_queries_met",
    "result_perf_constraints_met",
    "early_stopping_met",
)

SUT_SCRIPT = Path(__file__).with_name("mlperf_sut_openai.py")
RETRY_SCRIPT = Path(__file__).with_name("mlperf_retry_openai.py")
DETAIL_LOG = "mlperf_log_detail.txt"
SUMMARY_LOG = "mlperf_log_summary.txt"
ACCURACY_LOG = "mlperf_log_accuracy.json"
SUT_STATS = "sut_stats.json"
SAMPLE_TIMES = "sample_times.json"
SAMPLE_QUESTIONS = "sample_questions.json"
RETRIES = "retries.json"
ANSWERS_LOG = "answers.jsonl"

#: When an accuracy run asks unsolved questions again: once LoadGen's run is graded, or during that run.
RETRY_WHEN = ("end", "first_pass")
DEFAULT_RETRY_WHEN = "end"

#: Seconds of the run's timeout kept for ending the retries and writing the result.
RETRY_MARGIN = 60.0

EVALUATION_TIMEOUT = 3 * 3600.0
DOWNLOAD_CHUNK = 1 << 20

#: The scores the reference evaluations print, as MLCommons' submission checker reads them.
SCORES = ("rouge1", "rouge2", "rougeL", "rougeLsum", "gen_len", "gen_num", "tokens_per_sample", "exact_match")


class MlperfInstallError(HarnessInstallError):
    """The harness or dataset could not be installed; the message names the step and its output."""


@dataclass(frozen=True)
class MlperfHarness(VenvHarness):
    """The pinned mlcommons/inference checkout under *root*, the datasets, and the venv LoadGen runs in."""

    root: Path = DEFAULT_MLPERF_HOME
    inference_ref: str = INFERENCE_REF

    name: ClassVar[str] = "MLPerf"
    install_error: ClassVar[type[HarnessInstallError]] = MlperfInstallError

    @property
    def inference_dir(self) -> Path:
        return self.root / "inference"

    def reference_dir(self, benchmark: Benchmark) -> Path:
        return self.inference_dir / benchmark.reference_dir

    def dataset_path(self, dataset: DatasetFile) -> Path:
        return self.root / "datasets" / dataset.path

    @property
    def hf_home(self) -> Path:
        """The Hugging Face cache the evaluations download tokenizers and datasets into."""
        return self.root / "huggingface"

    def _wanted(self) -> dict[str, Any]:
        return {
            "inference": self.inference_ref,
            "references": sorted(benchmark.reference_dir for benchmark in BENCHMARKS.values()),
            "graders": [ref for _, ref, _ in GRADERS],
            "python": PYTHON_VERSION,
            "requirements": [*SUT_REQUIREMENTS, *ACCURACY_REQUIREMENTS],
        }

    def install(self) -> bool:
        """
        Check out the references and graders and build the venv; returns False when already installed.

        Raises :class:`MlperfInstallError` naming the step that failed.
        """
        if self.is_installed():
            return False
        uv = self._start_install()
        self._checkout(INFERENCE_REPO, self.inference_dir, self.inference_ref, sparse=self._wanted()["references"])
        for repo, ref, path in GRADERS:
            self._checkout(repo, self.inference_dir / path, ref)
        self._build_venv(
            uv,
            PYTHON_VERSION,
            ("install torch (CPU, for the accuracy evaluations)", ["torch", "--index-url", TORCH_INDEX]),
            ("install LoadGen and the evaluations' requirements", [*SUT_REQUIREMENTS, *ACCURACY_REQUIREMENTS]),
        )
        self._finish_install()
        return True

    def download_dataset(self, dataset: DatasetFile) -> bool:
        """
        Download *dataset* from MLCommons' storage and check its md5, as their r2-downloader does;
        returns False when it is already there.
        """
        path = self.dataset_path(dataset)
        if path.is_file():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        digest = hashlib.md5()
        try:
            with requests.get(dataset.url, stream=True, timeout=60) as response:
                response.raise_for_status()
                with partial.open("wb") as out:
                    for chunk in response.iter_content(DOWNLOAD_CHUNK):
                        out.write(chunk)
                        digest.update(chunk)
        except (requests.RequestException, OSError) as exc:
            partial.unlink(missing_ok=True)
            raise MlperfInstallError(f"could not download {dataset.url}: {exc}") from exc
        if digest.hexdigest() != dataset.md5:
            partial.unlink(missing_ok=True)
            raise MlperfInstallError(f"{dataset.url} has md5 {digest.hexdigest()}, not {dataset.md5}; run again")
        partial.rename(path)
        return True


def parse_detail_log(path: Path) -> dict[str, Any]:
    """LoadGen's ``:::MLLOG`` entries in *path*, as ``{key: value}``, the last value of each key."""
    entries: dict[str, Any] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        _, marker, payload = line.partition(":::MLLOG ")
        if not marker:
            continue
        try:
            entry = json.loads(payload)
        except ValueError:
            continue
        entries[entry["key"]] = entry.get("value")
    return entries


def parse_scores(output: str) -> dict[str, float]:
    """
    The scores an evaluation prints, the last of each, e.g. ``{'rouge1': '38.79', ...,
    'gen_len': np.int64(8167644)}`` or ``'exact_match': 83.130``.
    """
    pattern = rf"'({'|'.join(SCORES)})': (?:np\.\w+\()?'?([\d.]+)"
    return {key: float(value) for key, value in re.findall(pattern, output)}


def tokens_per_sample(accuracy_log: Path) -> float | None:
    """The mean number of tokens generated per sample in LoadGen's accuracy log, each sample once."""
    try:
        entries = json.loads(accuracy_log.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    counts = {}
    for entry in entries:
        counts.setdefault(entry["qsl_idx"], len(entry["data"]) // 8)
    return sum(counts.values()) / len(counts) if counts else None


@dataclass(frozen=True)
class SampleTime:
    """One sample's times in seconds from mlperf_sut_openai.py's start; first_token only when streamed."""

    index: int
    issued: float
    sent: float
    first_token: float | None
    finished: float
    tokens: int
    failed: bool

    @property
    def seconds(self) -> float:
        """From LoadGen issuing the sample to its answer, waiting for a free request slot included."""
        return self.finished - self.issued


def read_sample_times(path: Path) -> dict[int, SampleTime]:
    """Each sample's times in mlperf_sut_openai.py's sample_times.json, by dataset index; {} when unreadable."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        columns = content["columns"]
        times = [SampleTime(**dict(zip(columns, row, strict=True))) for row in content["rows"]]
    except OSError, ValueError, KeyError, TypeError:
        return {}
    return {time.index: time for time in times}


def read_sample_questions(path: Path) -> dict[int, int]:
    """Each sample's question in mlperf_sut_openai.py's sample_questions.json, by dataset index; {} when unreadable."""
    try:
        return {index: int(question) for index, question in enumerate(json.loads(path.read_text(encoding="utf-8")))}
    except OSError, ValueError, TypeError:
        return {}


@dataclass(frozen=True)
class Retries:
    """
    The questions asked again after an accuracy run: when that *started* and *ended*, on
    :func:`time.monotonic`'s clock, whether the run's timeout ended it, the requests that failed, each
    retry's answer, and the accuracy run's answers graded again, by dataset index. *in_first_pass* is
    whether they were asked while the accuracy run went on.
    """

    started: float
    ended: float
    out_of_time: bool
    failed: int
    answers: tuple[Answer, ...]
    regraded: Mapping[int, bool]
    in_first_pass: bool = False


def read_retries(path: Path, groups: Mapping[int, str]) -> Retries:
    """mlperf_retry_openai.py's retries.json, whose samples' question sets are *groups*; ValueError when unreadable."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        tries = [dict(zip(content["columns"], row, strict=True)) for row in content["tries"]]
        return Retries(
            started=content["started"],
            ended=content["ended"],
            out_of_time=content["out_of_time"],
            failed=sum(row["failed"] for row in tries),
            answers=tuple(
                Answer(
                    sample=row["sample"],
                    group=groups[row["sample"]],
                    correct=row["correct"],
                    tokens=row["tokens"],
                    seconds=row["finished"] - row["issued"],
                    question=row["question"],
                    retry=True,
                )
                for row in tries
            ),
            regraded={int(sample): correct for sample, correct in content["regraded"].items()},
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{path} is unreadable: {type(exc).__name__}: {exc}") from exc


def sut_timing(times: Iterable[SampleTime]) -> dict[str, float]:
    """
    LoadGen's throughput and latency results, under its detail log keys, from the SUT's own sample
    times, for runs LoadGen does not time (accuracy mode); {} without samples.
    """
    times = list(times)
    if not times:
        return {}
    seconds = max(time.finished for time in times) - min(time.issued for time in times)
    if seconds <= 0:
        return {}
    completed = [time for time in times if not time.failed]
    latencies = [time.seconds for time in times]
    return {
        "result_samples_per_second": len(times) / seconds,
        "result_completed_samples_per_sec": len(completed) / seconds,
        "result_tokens_per_second": sum(time.tokens for time in times) / seconds,
        "result_completed_tokens_per_second": sum(time.tokens for time in completed) / seconds,
        "result_mean_latency_ns": round(statistics.fmean(latencies) * 1e3) * 1e6,
        "result_max_latency_ns": round(max(latencies) * 1e3) * 1e6,
    }


@dataclass
class MlperfResult:
    """
    One MLPerf run: LoadGen's detail log entries (:attr:`detail`) and summary, the SUT's request
    counts, and in accuracy mode the evaluation's scores, whose failure to compute is recorded here,
    and each answer's grade where the evaluation gives them. *inference_ended* is when LoadGen was done,
    before the evaluation, on :func:`time.monotonic`'s clock. *retries* are the questions asked again,
    whose answers *answers* holds too, or None with the reason in *retries_error*.
    """

    run_dir: Path
    mode: str
    detail: dict[str, Any]
    summary: str
    sut_stats: dict[str, Any]
    accuracy: dict[str, float] = field(default_factory=dict)
    accuracy_error: str = ""
    answers: list[Answer] = field(default_factory=list)
    sample_times: dict[int, SampleTime] = field(default_factory=dict)
    inference_ended: float | None = None
    retries: Retries | None = None
    retries_error: str = ""

    @property
    def requests(self) -> int:
        return int(self.sut_stats.get("requests") or 0)

    @property
    def errors(self) -> int:
        return int(self.sut_stats.get("errors") or 0)

    @property
    def error_rate(self) -> float | None:
        return self.errors / self.requests if self.requests else None

    @property
    def validity(self) -> str | None:
        """LoadGen's VALID or INVALID, in performance mode only."""
        return self.detail.get("result_validity")

    @property
    def invalid_reason(self) -> str:
        """Why LoadGen found the run INVALID: its own reason, else the checks it did not meet."""
        if reason := (self.detail.get("result_invalid_reason") or "").strip():
            return reason
        failed = [check for check in VALIDITY_CHECKS if self.detail.get(check) is False]
        return "not met: " + ", ".join(failed) if failed else "see its summary"


class MlperfWorkload(HarnessWorkload):
    """
    One run of *benchmark*, one scenario and mode against one server serving *model*.

    When *model* is not the benchmark's reference model, its prompts go as chat messages and the
    run is :attr:`official` no more. *sut_options* become mlperf_sut_openai.py flags by the same
    rules as AgentX's aiperf_options; without a request_timeout, a request may take as long as the
    run's *timeout*, since Offline sends more requests than the server runs at once.
    *loadgen_settings* go into the run's user.conf as ``<benchmark>.<scenario>.<key> = <value>``,
    over the mlperf.conf LoadGen has built in. *min_correct_pct* is the percentage of the questions
    an accuracy run's productivity per watt counts that must be answered correctly. Where the
    evaluation grades each answer, a question none of its repeats answers is asked again until an answer
    is correct, up to *max_retries* times after its first try, repeats included, or the run's *timeout*:
    after LoadGen's run when *retry_when* is ``end``, during it when ``first_pass``.
    """

    workload_name = "MLPerf"
    log_name = "mlperf.log"

    def __init__(
        self,
        *,
        harness: MlperfHarness,
        benchmark: Benchmark,
        api_server: str,
        model: str,
        scenario: str,
        mode: str,
        run_dir: Path,
        sut_options: Mapping[str, Any] | None = None,
        loadgen_settings: Mapping[str, Any] | None = None,
        timeout: float = 7200.0,
        min_correct_pct: float = DEFAULT_MIN_CORRECT_PCT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_when: str = DEFAULT_RETRY_WHEN,
    ):
        super().__init__(harness=harness, run_dir=run_dir, timeout=timeout)
        self._min_correct_pct = check_min_correct_pct(min_correct_pct)
        self._max_retries = check_max_retries(max_retries)
        if retry_when not in RETRY_WHEN:
            raise ValueError(f"retry_when must be one of {', '.join(RETRY_WHEN)}, not {retry_when!r}")
        self._retry_when = retry_when
        self._first_pass_retries: Future[CommandResult] | None = None
        self._retry_cancel = threading.Event()
        self._benchmark = benchmark
        self._api_server = api_server
        self._model = model
        self._scenario = scenario
        self._mode = mode
        self._sut_options = dict(sut_options or {})
        self._loadgen_settings = dict(loadgen_settings or {})

    @property
    def harness(self) -> MlperfHarness:
        return self._harness

    @property
    def benchmark(self) -> Benchmark:
        return self._benchmark

    @property
    def model(self) -> str:
        return self._model

    @property
    def official(self) -> bool:
        """True when the server serves the benchmark's reference model, so the run is an MLPerf result."""
        return self._model == self._benchmark.reference_model

    @property
    def scenario(self) -> str:
        return self._scenario

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def dataset_path(self) -> Path:
        return self._harness.dataset_path(self._benchmark.dataset_for(self._mode))

    @property
    def min_correct_pct(self) -> float:
        return self._min_correct_pct

    @property
    def max_retries(self) -> int:
        return self._max_retries

    @property
    def retry_when(self) -> str:
        return self._retry_when

    @property
    def _retries_in_first_pass(self) -> bool:
        return (
            self._retry_when == "first_pass"
            and self._mode == "accuracy"
            and bool(self._benchmark.graded_answers and self._max_retries)
        )

    @property
    def sut_options(self) -> dict[str, Any]:
        return dict(self._sut_options)

    @property
    def generation(self) -> dict[str, Any]:
        return self._benchmark.generation_for(self._mode)

    @property
    def user_conf_lines(self) -> list[str]:
        name = self._benchmark.loadgen_name
        return [f"{name}.{self._scenario}.{key} = {value}" for key, value in self._loadgen_settings.items()]

    def build_command(self) -> list[str]:
        self._run_dir.mkdir(parents=True, exist_ok=True)
        user_conf = self._run_dir / "user.conf"
        user_conf.write_text("".join(f"{line}\n" for line in self.user_conf_lines), encoding="utf-8")
        return self._record_command([
            str(self._harness.python), str(SUT_SCRIPT),
            "--scenario", self._scenario,
            "--mode", self._mode,
            "--api-server", self._api_server,
            "--model", self._model,
            "--dataset-path", str(self.dataset_path),
            *self._prompt_argv(),
            "--generation", json.dumps(self.generation),
            "--lg-model-name", self._benchmark.loadgen_name,
            "--user-conf", str(user_conf),
            "--output-log-dir", str(self._run_dir),
            *(["--answers-log", str(self._run_dir / ANSWERS_LOG)] if self._retries_in_first_pass else []),
            *benchmark_option_argv({"request_timeout": self._timeout, **self._sut_options}),
        ])  # fmt: skip

    def _prompt_argv(self) -> list[str]:
        if self.official:
            return ["--token-column", self._benchmark.token_column]
        return ["--chat-messages", self._benchmark.name]

    def _run_command_sync(self) -> MlperfResult:
        if not self._retries_in_first_pass:
            return super()._run_command_sync()
        self._run_dir.mkdir(parents=True, exist_ok=True)
        answers_log = self._run_dir / ANSWERS_LOG
        answers_log.unlink(missing_ok=True)
        self._retry_cancel.clear()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlperf-retries") as pool:
            self._first_pass_retries = pool.submit(
                self._run_retries,
                self._timeout - RETRY_MARGIN,
                self._retry_cancel,
                "--follow",
                str(answers_log.resolve()),
            )
            try:
                return super()._run_command_sync()
            finally:
                self._retry_cancel.set()

    def stop(self) -> None:
        self._retry_cancel.set()
        super().stop()

    def parse_output(self, result: CommandResult) -> MlperfResult:
        inference_ended = time.monotonic()
        self._save_log(result)
        try:
            detail = parse_detail_log(self._run_dir / DETAIL_LOG)
            sut_stats = json.loads((self._run_dir / SUT_STATS).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"LoadGen exited cleanly but left no readable logs in {self._run_dir}: {exc}") from exc
        summary_path = self._run_dir / SUMMARY_LOG
        outcome = MlperfResult(
            run_dir=self._run_dir,
            mode=self._mode,
            detail=detail,
            summary=summary_path.read_text(encoding="utf-8") if summary_path.is_file() else "",
            sut_stats=sut_stats,
            sample_times=read_sample_times(self._run_dir / SAMPLE_TIMES),
            inference_ended=inference_ended,
        )
        if self._mode == "accuracy":
            outcome.accuracy, outcome.accuracy_error = self._evaluate(sut_stats.get("samples"))
            if self._benchmark.graded_answers:
                times = outcome.sample_times
                questions = read_sample_questions(self._run_dir / SAMPLE_QUESTIONS)
                outcome.answers = [
                    replace(
                        answer,
                        seconds=times[answer.sample].seconds if answer.sample in times else None,
                        question=questions.get(answer.sample),
                    )
                    for answer in read_graded_answers(self._run_dir / self._benchmark.graded_answers)
                ]
                if questions and outcome.answers and self._max_retries:
                    self._retry(outcome)
        return outcome

    def _retry(self, outcome: MlperfResult) -> None:
        """Ask the questions *outcome* has no correct answer to again, or wait for that, adding the answers to it."""
        if self._first_pass_retries is not None:
            done = self._first_pass_retries.result()
        else:
            time_limit = self._timeout - (time.time() - self._start_time) - RETRY_MARGIN
            if time_limit <= 0:
                outcome.retries_error = "the run's timeout left no time for them"
                return
            done = self._run_retries(time_limit, self._cancel_event)
        if not done.success:
            outcome.retries_error = f"{RETRY_SCRIPT.name} failed (exit status {done.returncode}):\n{tail(done.stderr)}"
            return
        try:
            retries = read_retries(self._run_dir / RETRIES, {answer.sample: answer.group for answer in outcome.answers})
        except ValueError as exc:
            outcome.retries_error = str(exc)
            return
        outcome.retries = replace(retries, in_first_pass=self._first_pass_retries is not None)
        outcome.answers = [
            *(replace(a, correct=retries.regraded.get(a.sample, a.correct)) for a in outcome.answers),
            *retries.answers,
        ]

    def _run_retries(self, time_limit: float, cancel_event: threading.Event, *extra: str) -> CommandResult:
        """Run mlperf_retry_openai.py for up to *time_limit* seconds, its output in retries.log."""
        options = {
            key: value for key, value in self._sut_options.items() if key in ("max_concurrency", "request_timeout")
        }
        argv = [
            str(self._harness.python), str(RETRY_SCRIPT),
            "--api-server", self._api_server,
            "--model", self._model,
            "--dataset-path", str(self.dataset_path),
            *self._prompt_argv(),
            "--generation", json.dumps(self.generation),
            "--run-dir", str(self._run_dir.resolve()),
            "--reference-dir", str(self._harness.reference_dir(self._benchmark)),
            "--max-retries", str(self._max_retries),
            "--time-limit", f"{time_limit:.0f}",
            *([] if self.official else ["--boxed-choices"]),
            *extra,
            *benchmark_option_argv({"request_timeout": self._timeout, **options}),
        ]  # fmt: skip
        done = run_cancellable_command(
            argv,
            timeout=time_limit + RETRY_MARGIN / 2,
            cancel_event=cancel_event,
            env=venv_environ(HF_HOME=str(self._harness.hf_home)),
        )
        (self._run_dir / "retries.log").write_text(done.stdout + done.stderr, encoding="utf-8")
        return done

    def _evaluate(self, count: int | None) -> tuple[dict[str, float], str]:
        """The reference evaluation's scores of the accuracy log, or ``(scores so far, reason)``."""
        if not (self.official or self._benchmark.scores_any_tokenizer):
            return {}, (
                f"{self._benchmark.name}'s evaluation decodes with {self._benchmark.reference_model}'s tokenizer, "
                f"so it cannot score {self._model}"
            )
        log = self._run_dir / ACCURACY_LOG
        fields = {
            "log": str(log),
            "dataset": str(self.dataset_path),
            "tokenizer": self._model,
            "count": str(count or ""),
            "run_dir": str(self._run_dir),
        }
        argv = [str(self._harness.python), *(arg.format(**fields) for arg in self._benchmark.evaluation)]
        name = self._benchmark.evaluation[0]
        try:
            # A Hugging Face cache of its own: vLLM's containers create the usual one as root.
            done = self._venv_run(
                argv,
                EVALUATION_TIMEOUT,
                cwd=self._harness.reference_dir(self._benchmark),
                HF_HOME=str(self._harness.hf_home),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {}, f"{name} did not run: {exc}"
        (self._run_dir / "evaluation.log").write_text(done.stdout + done.stderr, encoding="utf-8")
        scores = parse_scores(done.stdout)
        if "tokens_per_sample" not in scores and (mean := tokens_per_sample(log)) is not None:
            scores["tokens_per_sample"] = round(mean, 1)
        # Some evaluations exit 0 after a traceback, so a run without its main score has failed too.
        if done.returncode != 0 or self._benchmark.targets[0].score not in scores:
            return scores, f"{name} failed (exit status {done.returncode}):\n{tail(done.stderr or done.stdout)}"
        return scores, ""
