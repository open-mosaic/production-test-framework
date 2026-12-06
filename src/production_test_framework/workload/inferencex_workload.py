# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2025 Delos Data, Inc.

"""
InferenceX benchmark workload: runs the InferenceX benchmark client image's ``serving`` command
via ``docker run`` and reads the JSON result it writes with ``--save-result``.

The workload is a pure client -- it drives load against an already-running deployment and never
launches a server.
"""

import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any

from production_test_framework.ssh import CommandResult
from production_test_framework.workload.command_workload import CommandWorkload, WorkloadCancelled
from production_test_framework.workload.docker_mixin import DockerContainerMixin
from production_test_framework.workload.workload import WorkloadStatus

__all__ = [
    "CONTAINER_WORKDIR",
    "DEFAULT_AGENTIC_OPTIONS",
    "DEFAULT_BENCHMARK_OPTIONS",
    "DEFAULT_IMAGE_NAME",
    "DEFAULT_INFERENCEX_MODE",
    "BenchmarkCancelled",
    "BenchmarkResultMissing",
    "InferencexBenchmarkResult",
    "InferencexMode",
    "InferencexWorkload",
    "WorkloadCancelled",
    "benchmark_option_argv",
    "inferencex_options",
    "parse_benchmark_result",
]

BenchmarkCancelled = WorkloadCancelled


class BenchmarkResultMissing(RuntimeError):
    """Raised when a run wrote no usable JSON result."""


# Applied under whatever the caller passes, so a workload given only its image still targets the
# usual single-node vLLM stack. This is data, not logic -- the class attaches no meaning to
# these keys, and a caller can override any of them or drop one entirely by passing None.
#
# To target a disaggregated deployment behind one frontend, pass base_url and drop host/port::
#
#     benchmark_options={"base_url": "http://frontend:8000", "host": None, "port": None}
DEFAULT_BENCHMARK_OPTIONS: Mapping[str, Any] = {
    "host": "localhost",
    "port": 8080,
    "model": "Qwen/Qwen3-8B",
    "backend": "vllm",
    "dataset_name": "random",
    "save_result": True,
    "result_dir": ".",
    "result_filename": "inferencex-result.json",
}

# The benchmark client image's results directory and working directory. The output directory is
# bind-mounted here, and a relative ``result_dir`` resolves here.
CONTAINER_WORKDIR = PurePosixPath("/results")

# The image entrypoint's command that runs ``benchmark_serving`` with the flags unchanged.
SERVING_COMMAND = "serving"

DEFAULT_IMAGE_NAME = "ghcr.io/thurttdd/inferencex-bench:0.1.0-rc.1"

# Flags that set where the result is written. They come only from these benchmark_options keys,
# where the workload can check them: never from benchmark_extra_args, or from another spelling
# of the key.
_RESULT_PATH_OPTIONS = {"--result-dir": "result_dir", "--result-filename": "result_filename"}
_RESULT_PATH_FLAGS = tuple(_RESULT_PATH_OPTIONS)


class InferencexMode(StrEnum):
    """The shape of load an InferenceX run drives."""

    FIXED = "fixed"
    AGENTIC = "agentic"


DEFAULT_INFERENCEX_MODE = InferencexMode.AGENTIC

# Agentic load for a caller with no agentic options of its own: long prompts sharing a prefix, as
# an agent re-sends its growing context, and short answers, as a tool call is.
DEFAULT_AGENTIC_OPTIONS: Mapping[str, Any] = {
    "num_prompts": 32,
    "max_concurrency": 8,
    "random_input_len": 8192,
    "random_output_len": 64,
    "random_prefix_len": 1024,
    "random_range_ratio": 0.5,
}


def inferencex_options(
    benchmark_options: Mapping[str, Any],
    agentic_options: Mapping[str, Any] | None,
    mode: InferencexMode | str,
) -> dict[str, Any]:
    """
    The benchmark options for a run in *mode*, as a new dict the caller may extend.

    Fixed mode returns *benchmark_options* as written. Agentic mode layers *agentic_options* over
    them, or DEFAULT_AGENTIC_OPTIONS when that is None, so flags that do not describe the load's
    shape -- warmups, ``ignore_eos`` -- apply to both. A string *mode* is validated against
    InferencexMode, raising ValueError for anything else.
    """
    options = dict(benchmark_options)
    if InferencexMode(mode) is InferencexMode.AGENTIC:
        options.update(DEFAULT_AGENTIC_OPTIONS if agentic_options is None else agentic_options)
    return options


@dataclass
class InferencexBenchmarkResult:
    """
    Parsed JSON result of a ``benchmark_serving.py`` run.

    Every numeric field lands in :attr:`metrics` under a normalised key, so a field added
    upstream is captured without a change here. The properties below name the ones we actually
    assert on and are conveniences over the same dict; several of them differ from the JSON's own
    spelling, which is why they exist at all.
    """

    metrics: dict[str, float] = field(default_factory=dict)
    raw_output: str = ""

    def _int(self, key: str) -> int | None:
        value = self.metrics.get(key)
        return None if value is None else int(value)

    @property
    def successful_requests(self) -> int | None:
        return self._int("completed")

    @property
    def total_input_tokens(self) -> int | None:
        return self._int("total_input_tokens")

    @property
    def total_generated_tokens(self) -> int | None:
        return self._int("total_output_tokens")

    @property
    def duration_seconds(self) -> float | None:
        return self.metrics.get("duration")

    @property
    def request_throughput(self) -> float | None:
        """Requests per second."""
        return self.metrics.get("request_throughput")

    @property
    def request_goodput(self) -> float | None:
        """
        Requests per second meeting the SLOs -- only present when goodput was requested.

        The JSON spells this key ``"request_goodput:"``, trailing colon included; :func:`_metric_key`
        strips it. Do not "fix" that by matching ``request_goodput`` upstream without checking, or
        this silently reads ``None`` forever.
        """
        return self.metrics.get("request_goodput")

    @property
    def output_token_throughput(self) -> float | None:
        """Generated tokens per second."""
        return self.metrics.get("output_throughput")

    @property
    def total_token_throughput(self) -> float | None:
        """Input plus generated tokens per second."""
        return self.metrics.get("total_token_throughput")

    @property
    def latency_ms(self) -> dict[str, float]:
        """Every millisecond metric, keyed without the unit suffix: ``mean_ttft``, ``p99_tpot``."""
        return {key.removesuffix("_ms"): value for key, value in self.metrics.items() if key.endswith("_ms")}

    @property
    def passed(self) -> bool:
        """True when the run reported a duration and completed at least one request."""
        if self.duration_seconds is None:
            return False
        return bool(self.successful_requests)


def _metric_key(label: str) -> str:
    """
    Normalise a JSON field name into a dict key.

    ``"p99.9_ttft_ms"`` -> ``"p99_9_ttft_ms"`` (a fractional percentile keeps its precision
    rather than colliding with ``p99``), and ``"request_goodput:"`` -> ``"request_goodput"``,
    dropping the trailing colon that field carries upstream.
    """
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def parse_benchmark_result(payload: str, raw_output: str = "") -> InferencexBenchmarkResult:
    """
    Read the JSON result that ``--save-result`` wrote.

    *payload* is the file's text. *raw_output* is the run's stdout, kept on the result for
    debugging.

    Raises :class:`BenchmarkResultMissing` when *payload* is not valid JSON, or when it is not an
    object.
    """
    try:
        data = json.loads(payload)
    except ValueError as exc:
        raise BenchmarkResultMissing(
            f"the benchmark result is not valid JSON: {exc}. The full output is on the workload's command_result."
        ) from exc

    if not isinstance(data, dict):
        raise BenchmarkResultMissing(f"expected a JSON object as the benchmark result, got {type(data).__name__}.")

    result = InferencexBenchmarkResult(raw_output=raw_output)
    for name, value in data.items():
        # bool is an int subclass, and a flag recorded in the result is not a measurement.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        result.metrics[_metric_key(name)] = float(value)
    return result


def _flag_for(key: str) -> str:
    """``"num_prompts"`` -> ``"--num-prompts"``; a key that is already a flag is left alone."""
    if key.startswith("-"):
        return key
    return "--" + key.replace("_", "-")


def benchmark_option_argv(options: Mapping[str, Any]) -> list[str]:
    """
    Convert a mapping of options into command-line arguments.

    The conversion follows argparse's conventions rather than a table of the flags
    ``benchmark_serving.py`` happens to support today, so a flag added upstream works here with
    no change to this file:

    * ``None`` and ``False`` emit nothing -- the upstream default applies, and ``None`` is how a
      caller drops one of :data:`DEFAULT_BENCHMARK_OPTIONS`
    * ``True`` emits a bare flag, for ``store_true`` options
    * a mapping emits ``--flag K=V K=V`` (``--metadata``)
    * a list/tuple/set emits ``--flag V V`` (``--goodput``, ``--lora-modules``)
    * anything else emits ``--flag str(value)``

    Note that ``0`` and ``""`` are emitted: only ``None`` and ``False`` are skipped, so
    ``{"seed": 0}`` still produces ``--seed 0``.
    """
    args: list[str] = []
    for key, value in options.items():
        if value is None or value is False:
            continue
        flag = _flag_for(key)
        if value is True:
            args.append(flag)
        elif isinstance(value, Mapping):
            args.append(flag)
            args.extend(f"{k}={v}" for k, v in value.items())
        elif isinstance(value, (list, tuple, set)):
            args.append(flag)
            args.extend(str(v) for v in value)
        else:
            args.extend([flag, str(value)])
    return args


class InferencexWorkload(DockerContainerMixin, CommandWorkload):
    """
    Run InferenceX ``benchmark_serving`` in the InferenceX benchmark client image, on the same
    host (requires ``docker`` on PATH).

    The image runs as built: its entrypoint gets ``serving`` and the benchmark flags. It is
    :data:`DEFAULT_IMAGE_NAME` unless *image_name* names another InferenceX benchmark client image
    (``inferencex-bench``).

    A host directory is bind-mounted at the image's ``/results``, and the run reads the
    ``--save-result`` file from it. Give *output_dir* to keep the output, for example the
    ``--save-detailed`` data: the directory is created when missing and is not removed, and a
    result file from an earlier run is deleted before the next run. Without it, each run gets a
    new temporary directory that is removed when that run ends. The container runs as the user
    that runs this process, so that user owns the files.

    The directory is a host path, so the Docker daemon must run on this machine.
    """

    workload_name = "Inferencex"
    container_name_prefix = "inferencex"

    def __init__(
        self,
        *,
        image_name: str = DEFAULT_IMAGE_NAME,
        container_name: str | None = None,
        output_dir: str | os.PathLike[str] | None = None,
        benchmark_options: Mapping[str, Any] | None = None,
        benchmark_extra_args: tuple[str, ...] = (),
        docker_exec_timeout: float = 600.0,
        env: Mapping[str, str] | None = None,
        docker_extra_args: tuple[str, ...] = (),
    ):
        if not image_name:
            raise ValueError("image_name must name an InferenceX benchmark client image")
        super().__init__(
            image_name=image_name,
            container_name=container_name,
            env=dict(env or {}),
            docker_extra_args=docker_extra_args,
            timeout=docker_exec_timeout,
        )

        self._benchmark_options = {**DEFAULT_BENCHMARK_OPTIONS, **(benchmark_options or {})}
        self._benchmark_extra_args = benchmark_extra_args
        self._docker_exec_timeout = docker_exec_timeout
        self._given_output_dir = Path(output_dir).absolute() if output_dir is not None else None
        # Set by start() for each run when no output_dir was given.
        self._output_dir = self._given_output_dir

        for key in self._benchmark_options:
            # benchmark_serving uses vLLM's FlexibleArgumentParser when vLLM is installed, which
            # reads "_" in a flag as "-".
            flag = _flag_for(key).replace("_", "-")
            if flag in _RESULT_PATH_OPTIONS and key != _RESULT_PATH_OPTIONS[flag]:
                raise ValueError(
                    f"benchmark_options key {key!r} is not allowed: use {_RESULT_PATH_OPTIONS[flag]!r}, "
                    "so the workload can find the result"
                )
        for arg in benchmark_extra_args:
            if arg.split("=", 1)[0] in _RESULT_PATH_FLAGS:
                raise ValueError(
                    f"{arg} is not allowed in benchmark_extra_args: set result_dir and "
                    "result_filename in benchmark_options, so the workload can find the result"
                )

        path = self._result_path()
        # pathlib keeps "..", so a path that climbs out of /results is rejected by its parts.
        if path is not None and (".." in path.parts or not path.is_relative_to(CONTAINER_WORKDIR)):
            raise ValueError(
                f"the result file {path} is outside {CONTAINER_WORKDIR}, the only directory that "
                "reaches the host: give result_dir under it, or a relative one"
            )

    @property
    def benchmark_options(self) -> dict[str, Any]:
        """The effective options, defaults included -- useful for logging what a run was given."""
        return dict(self._benchmark_options)

    @property
    def output_dir(self) -> Path | None:
        """
        The host directory mounted at the container's ``/results``.

        None before the first run when no *output_dir* was given.
        """
        return self._output_dir

    def _benchmark_inner_argv(self) -> list[str]:
        return [
            SERVING_COMMAND,
            *benchmark_option_argv(self._benchmark_options),
            # Last, so an explicit escape-hatch flag can override anything set above.
            *self._benchmark_extra_args,
        ]

    def _result_path(self) -> PurePosixPath | None:
        """
        Where ``--save-result`` will write in the container, or None when the caller turned it off.

        A relative path resolves against the image's working directory, :data:`CONTAINER_WORKDIR`.
        """
        options = self._benchmark_options
        if not options.get("save_result"):
            return None
        filename = options.get("result_filename")
        if not filename:
            return None
        directory = options.get("result_dir") or ""
        # Joining an absolute directory replaces CONTAINER_WORKDIR, as it does in the container.
        return CONTAINER_WORKDIR / str(directory) / str(filename)

    def _host_result_path(self) -> Path | None:
        """Where the ``--save-result`` file appears on the host, or None when it is turned off."""
        path = self._result_path()
        if path is None or self._output_dir is None:
            return None
        return self._output_dir / path.relative_to(CONTAINER_WORKDIR)

    def build_command(self) -> list[str]:
        if self._output_dir is None:
            raise RuntimeError("no output directory yet: give output_dir, or call start()")
        # --network host is what lets a host/port endpoint reach a server published on the
        # host; everything else about the docker invocation is the base class's.
        return [
            *self.docker_run_argv(
                "--network",
                "host",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                # A relative result_dir resolves here, so it must not depend on the image's WORKDIR.
                "--workdir",
                str(CONTAINER_WORKDIR),
                "-v",
                f"{self._output_dir}:{CONTAINER_WORKDIR}",
            ),
            *self._benchmark_inner_argv(),
        ]

    def start(self):
        if self.status == WorkloadStatus.RUNNING:
            # Before any change to the output directory, which the running run still uses.
            raise RuntimeError(f"{self.workload_name} workload already running")
        if self._given_output_dir is None:
            # A new directory for each run: its name cannot be guessed, it cannot already hold
            # other data, and an earlier run's cleanup cannot remove it.
            run_dir = Path(tempfile.mkdtemp(prefix=f"{self.container_name}-"))
            self._output_dir = run_dir
        else:
            run_dir = None
        # Made here, not by Docker, so the directory belongs to this user and not to root.
        # benchmark_serving also requires the result directory to exist.
        path = self._host_result_path()
        (self._output_dir if path is None else path.parent).mkdir(parents=True, exist_ok=True)
        if path is not None:
            # So a run that writes no result cannot return the result of an earlier run.
            path.unlink(missing_ok=True)
        super().start()
        if run_dir is not None:
            # Tied to this run's future, so the directory goes when this run ends, and only then.
            self._completion_fut.add_done_callback(lambda _fut: shutil.rmtree(run_dir, ignore_errors=True))

    def parse_output(self, result: CommandResult) -> InferencexBenchmarkResult:
        path = self._host_result_path()
        if path is None:
            raise BenchmarkResultMissing(
                "save_result or result_filename is turned off, so the run wrote no JSON result."
            )
        try:
            payload = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise BenchmarkResultMissing(
                f"the run wrote no result file at {path}. Did it fail before writing it? "
                "The full output is on the workload's command_result."
            ) from exc
        return parse_benchmark_result(payload, raw_output=result.stdout)

    def _empty_result(self) -> InferencexBenchmarkResult | None:
        return None
