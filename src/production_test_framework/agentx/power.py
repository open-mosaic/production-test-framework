# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Power readings on a host: per-GPU power and activity from ``nvidia-smi`` or ``amd-smi``, which need
no privileges, and whole-server wall power from the BMC through ``ipmitool``, which needs root.
:class:`PowerSampler` reads them on one host or on each host a run's workers use, can also read
each vLLM worker's KV cache figures from its ``/metrics``, and notes which GPUs prefill and which
decode.
"""

import math
import re
import shlex
import statistics
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit

from ..gpus import AMD, NVIDIA, AmdSmiError, GpuVendor, amd_smi_json, smi_number
from ..host import Host
from ..vllm.metrics import MetricsUnavailable, WorkerReading, worker_reading
from ..vllm.server import VllmWorker

__all__ = [
    "AMD_GPU_LIMIT_ARGS",
    "AMD_GPU_METRIC_ARGS",
    "AMD_GPU_POWER_ARGS",
    "GPU_POWER_COMMAND",
    "GPU_READING_COMMAND",
    "NEEDS_SUDO",
    "SERVER_POWER_COMMAND",
    "GpuReading",
    "GpuSample",
    "PowerReadingUnavailable",
    "PowerSampler",
    "PowerSummary",
    "SudoRequired",
    "amd_power_limits",
    "gpu_power_watts",
    "gpu_readings",
    "server_power_watts",
]

GPU_POWER_COMMAND = ("nvidia-smi", "--query-gpu=power.draw,power.limit", "--format=csv,noheader,nounits")
#: utilization.gpu and utilization.memory: the share of the last sample period a kernel ran, and
#: device memory was read or written.
GPU_READING_COMMAND = (
    "nvidia-smi",
    "--query-gpu=index,power.draw,power.limit,utilization.gpu,utilization.memory",
    "--format=csv,noheader,nounits",
)
AMD_GPU_POWER_ARGS = ("metric", "--power")
AMD_GPU_METRIC_ARGS = ("metric", "--power", "--usage")
AMD_GPU_LIMIT_ARGS = ("static", "--limit")
SERVER_POWER_COMMAND = ("sudo", "ipmitool", "dcmi", "power", "reading")

DEFAULT_SAMPLE_INTERVAL = 5.0

NEEDS_SUDO = "need sudo privileges"


class PowerReadingUnavailable(RuntimeError):
    """A reading could not be taken; :attr:`command` is what to run by hand instead."""

    def __init__(self, command: str, reason: str):
        super().__init__(f"{command}: {reason}")
        self.command = command
        self.reason = reason


class SudoRequired(PowerReadingUnavailable):
    """The reading needs root, and sudo would not run without a password."""


@dataclass(frozen=True)
class GpuReading:
    """
    One GPU at one moment: power and its cap in watts, the % of time it was running a kernel
    (busy), and the % of time its memory was read or written; None where the tool reports none.
    *host* names its machine where a run samples several.
    """

    index: int
    power_w: float | None = None
    limit_w: float | None = None
    busy_pct: float | None = None
    memory_busy_pct: float | None = None
    host: str = ""

    @property
    def label(self) -> str:
        return _gpu_label(self.host, self.index)


def _gpu_label(host: str, index: int) -> str:
    """GPU *index*, named with its *host* where a run samples several."""
    return f"{host} GPU {index}" if host else f"GPU {index}"


@dataclass(frozen=True)
class GpuSample:
    """Every GPU's reading, and every vLLM worker's, at *seconds* after the sampler started."""

    seconds: float
    gpus: tuple[GpuReading, ...]
    workers: tuple[WorkerReading, ...] = ()


def gpu_power_watts(
    host: Host | None = None, vendor: GpuVendor = NVIDIA, amd_limits: dict[int, float | None] | None = None
) -> list[tuple[float, float | None]]:
    """
    ``(draw, limit)`` watts for each of *vendor*'s GPUs on *host*, else this machine; limit None if
    unknown. *amd_limits*, from :func:`amd_power_limits`, saves reading AMD's static caps again.
    """
    if vendor is AMD:
        return _amd_power_watts(host, amd_limits)
    command = shlex.join(GPU_POWER_COMMAND)
    result = (host or Host()).run(GPU_POWER_COMMAND, timeout=15)
    if not result.success:
        raise PowerReadingUnavailable(command, result.stderr or f"exit status {result.returncode}")
    readings = []
    for line in result.stdout.splitlines():
        try:
            draw, limit = (float(value) for value in line.split(","))
        except ValueError:
            continue
        readings.append((draw, limit))
    if not readings:
        raise PowerReadingUnavailable(command, "reported no GPU power")
    return readings


def gpu_readings(
    host: Host | None = None, vendor: GpuVendor = NVIDIA, amd_limits: dict[int, float | None] | None = None
) -> list[GpuReading]:
    """Each of *vendor*'s GPUs on *host*, else this machine, read once; see :func:`gpu_power_watts`."""
    if vendor is AMD:
        return _amd_readings(host, amd_limits)
    command = shlex.join(GPU_READING_COMMAND)
    result = (host or Host()).run(GPU_READING_COMMAND, timeout=15)
    if not result.success:
        raise PowerReadingUnavailable(command, result.stderr or f"exit status {result.returncode}")
    readings = []
    for line in result.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != 5 or not values[0].isdigit():
            continue
        readings.append(GpuReading(int(values[0]), *(smi_number(value) for value in values[1:])))
    if not readings:
        raise PowerReadingUnavailable(command, "reported no GPUs")
    return readings


def _amd_readings(host: Host | None, limits: dict[int, float | None] | None) -> list[GpuReading]:
    metrics = _amd_json(AMD_GPU_METRIC_ARGS, host)
    if limits is None:
        limits = amd_power_limits(host)
    readings = []
    for index, entry in sorted(metrics.items()):
        power, usage = entry.get("power") or {}, entry.get("usage") or {}
        readings.append(
            GpuReading(
                index,
                _first_number(power.get("socket_power"), power.get("average_socket_power")),
                limits.get(index),
                _first_number(usage.get("gfx_activity")),
                _first_number(usage.get("umc_activity")),
            )
        )
    if not readings:
        raise PowerReadingUnavailable(shlex.join(("amd-smi", *AMD_GPU_METRIC_ARGS)), "reported no GPUs")
    return readings


def _amd_json(args: tuple[str, ...], host: Host | None) -> dict[int, dict]:
    """amd-smi's JSON for *args*, by GPU index."""
    try:
        entries = amd_smi_json(host, *args, timeout=15)
    except AmdSmiError as exc:
        raise PowerReadingUnavailable(exc.command, exc.reason) from exc
    return {entry["gpu"]: entry for entry in entries if "gpu" in entry}


def _first_number(*values) -> float | None:
    """The first of *values* amd-smi reports as a number, skipping N/A."""
    return next((number for value in values if (number := smi_number(value)) is not None), None)


def amd_power_limits(host: Host | None = None) -> dict[int, float | None]:
    """Each AMD GPU's power cap in watts, by index, from amd-smi; None where it reports none."""
    caps = {}
    for index, entry in _amd_json(AMD_GPU_LIMIT_ARGS, host).items():
        limit = entry.get("limit") or {}
        ppt0 = limit.get("ppt0") or {}
        caps[index] = _first_number(ppt0.get("socket_power_limit"), limit.get("max_power"), limit.get("power_cap"))
    return caps


def _amd_power_watts(host: Host | None, limits: dict[int, float | None] | None) -> list[tuple[float, float | None]]:
    """Each AMD GPU's socket power, and its power cap, from amd-smi."""
    power = _amd_json(AMD_GPU_POWER_ARGS, host)
    if limits is None:
        limits = amd_power_limits(host)
    readings = []
    for index, entry in sorted(power.items()):
        reading = entry.get("power") or {}
        draw = _first_number(reading.get("socket_power"), reading.get("average_socket_power"))
        if draw is not None:
            readings.append((draw, limits.get(index)))
    if not readings:
        raise PowerReadingUnavailable(shlex.join(("amd-smi", *AMD_GPU_POWER_ARGS)), "reported no GPU power")
    return readings


def server_power_watts(host: Host | None = None) -> float:
    """The BMC's instantaneous wall power for *host*, else this machine, through non-interactive sudo."""
    command = shlex.join(SERVER_POWER_COMMAND)
    sudo, *rest = SERVER_POWER_COMMAND
    result = (host or Host()).run((sudo, "-n", *rest), timeout=30)
    if not result.success:
        reason = (result.stderr or f"exit status {result.returncode}").splitlines()[0]
        raise (SudoRequired if reason.startswith("sudo:") else PowerReadingUnavailable)(command, reason)
    match = re.search(r"Instantaneous power reading:\s*([\d.]+)\s*Watts", result.stdout)
    if match is None:
        raise PowerReadingUnavailable(command, "no instantaneous power reading in its output")
    return float(match.group(1))


def _mean(values) -> float | None:
    present = [value for value in values if value is not None]
    return statistics.mean(present) if present else None


@dataclass
class PowerSummary:
    """
    What a :class:`PowerSampler` saw, on every host it sampled: per-GPU figures are averaged across
    the GPUs, *gpu_count* adds up the hosts' GPUs, server wall power adds up the hosts' readings in
    the samples where every host was read, and *timeline* holds every sample. *gpu_roles* and
    *worker_roles* give each GPU (by :attr:`GpuReading.label`) and worker endpoint's vLLM role
    (``server``, ``prefill`` or ``decode``) where the sampler was given the workers, *worker_gpus*
    each such endpoint's number of GPUs, and *role_worker_gpus* each role's GPUs per worker, the
    same for each of its workers, whether or not their endpoints were read.
    """

    samples: int = 0
    gpu_count: int = 0
    gpu_limit_w: float | None = None
    gpu_avg_w: float | None = None
    gpu_max_w: float | None = None
    gpu_busy_avg_pct: float | None = None
    gpu_busy_max_pct: float | None = None
    gpu_memory_busy_avg_pct: float | None = None
    server_avg_w: float | None = None
    server_max_w: float | None = None
    server_unavailable: str | None = None
    errors: list[str] = field(default_factory=list)
    timeline: list[GpuSample] = field(default_factory=list)
    gpu_roles: dict[str, str] = field(default_factory=dict)
    worker_roles: dict[str, str] = field(default_factory=dict)
    worker_gpus: dict[str, int] = field(default_factory=dict)
    role_worker_gpus: dict[str, int] = field(default_factory=dict)


class PowerSampler:
    """
    Sample GPU power and activity, and server power when *server* is set, every *interval* seconds, on
    *host*, else this machine; given several *hosts* by hostname, *host* among them, on each of them.
    *server_unavailable* says why server power is not sampled, e.g. :data:`NEEDS_SUDO`. Given vLLM
    workers, :meth:`start` also samples their metrics.
    """

    def __init__(
        self,
        *,
        server: bool = False,
        server_unavailable: str | None = None,
        interval: float = DEFAULT_SAMPLE_INTERVAL,
        host: Host | None = None,
        hosts: Mapping[str, Host] | None = None,
        vendor: GpuVendor = NVIDIA,
    ):
        self._server = server
        several = len(hosts or ()) > 1 and host is not None
        #: The hosts sampled, by hostname; "" for *host* alone, whose GPUs then go unnamed
        self._hosts: dict[str, Host | None] = dict(hosts) if several else {"": host}
        self._own = host.hostname if several else ""
        self._vendor = vendor
        self._server_unavailable = server_unavailable
        self._interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = time.monotonic()
        self._timeline: list[GpuSample] = []
        self._limits: dict[str, list[float]] = {}
        self._gpu_counts: dict[str, int] = {}
        self._wall: list[float] = []
        self._samples = 0
        self._errors: dict[str, str] = {}
        self._amd_limits: dict[str, dict[int, float | None]] = {}
        self._metrics_urls: tuple[str, ...] = ()
        self._gpu_roles: dict[str, str] = {}
        self._worker_roles: dict[str, str] = {}
        self._worker_gpus: dict[str, int] = {}
        self._role_worker_gpus: dict[str, int] = {}

    def _gpu_readings(self, name: str) -> list[GpuReading]:
        host = self._hosts[name]
        try:
            # The caps are static: read them once, not every interval.
            if self._vendor is AMD and name not in self._amd_limits:
                self._amd_limits[name] = amd_power_limits(host)
            readings = gpu_readings(host, self._vendor, self._amd_limits.get(name))
        except PowerReadingUnavailable as exc:
            self._note("gpu", name, exc)
            return []
        return [replace(reading, host=name) for reading in readings]

    def _worker_reading(self, url: str) -> WorkerReading | None:
        try:
            return worker_reading(url)
        except MetricsUnavailable as exc:
            self._errors.setdefault("metrics", f"vLLM metrics: {exc}")
            return None

    def _server_watts(self, name: str) -> float | None:
        try:
            return server_power_watts(self._hosts[name])
        except PowerReadingUnavailable as exc:
            self._note("server", name, exc)
            return None

    def _note(self, kind: str, name: str, exc: Exception) -> None:
        """The first failure of each *kind* of reading on host *name*, as the report shows it."""
        self._errors.setdefault(f"{kind} {name}", f"{name}: {exc}" if name else str(exc))

    def _sample(self) -> None:
        """One sample, its readings taken at once so a slow one does not hold up the others."""
        self._samples += 1
        seconds = time.monotonic() - self._started
        threads = len(self._hosts) * (2 if self._server else 1) + len(self._metrics_urls)
        with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="power-reading") as pool:
            gpus = {name: pool.submit(self._gpu_readings, name) for name in self._hosts}
            servers = [pool.submit(self._server_watts, name) for name in self._hosts] if self._server else []
            workers = [pool.submit(self._worker_reading, url) for url in self._metrics_urls]
            by_host = {name: future.result() for name, future in gpus.items()}
            readings = [reading for host_readings in by_host.values() for reading in host_readings]
            worker_readings = [reading for future in workers if (reading := future.result()) is not None]
            server_watts = [future.result() for future in servers]
        # A server total only where every host was read, so that a missed host does not pass as a drop in power
        watts = sum(server_watts) if server_watts and None not in server_watts else None
        # Each host's GPUs as most read, and its caps as last read, so that a host missed in the last
        # sample still counts
        for name, host_readings in by_host.items():
            self._gpu_counts[name] = max(self._gpu_counts.get(name, 0), len(host_readings))
            if host_readings:
                self._limits[name] = [reading.limit_w for reading in host_readings if reading.limit_w is not None]
        if readings or worker_readings:
            self._timeline.append(GpuSample(seconds, tuple(readings), tuple(worker_readings)))
        if watts is not None:
            self._wall.append(watts)

    def _run(self) -> None:
        due = time.monotonic()
        while not self._stop.is_set():
            self._sample()
            now = time.monotonic()
            # Keep to the interval's marks; a sample that overran skips the ones it missed.
            due += self._interval * max(1, math.ceil((now - due) / self._interval))
            self._stop.wait(max(0.0, due - now))

    def start(self, workers: Sequence[VllmWorker] = (), metrics_urls: Sequence[str] | None = None) -> None:
        """
        Sample afresh until :meth:`stop`, reading each of the vLLM *workers*' metrics too, or those
        at *metrics_urls* when given, such as workers on other hosts. Among several hosts, a worker
        with an address runs on the host of its hostname, any other on *host*.
        """
        self._metrics_urls = (
            tuple(metrics_urls) if metrics_urls is not None else tuple(f"{worker.url}/metrics" for worker in workers)
        )
        read = {urlsplit(url).netloc for url in self._metrics_urls}
        # One host's GPUs go unnamed, as its readings do
        self._gpu_roles = {
            _gpu_label(worker.host_of(self._own) if self._own else "", gpu): worker.role
            for worker in workers
            for gpu in worker.gpus
        }
        known = {netloc: worker for worker in workers if (netloc := urlsplit(worker.url).netloc) in read}
        self._worker_roles = {netloc: worker.role for netloc, worker in known.items()}
        self._worker_gpus = {netloc: len(worker.gpus) for netloc, worker in known.items()}
        self._role_worker_gpus = {worker.role: len(worker.gpus) for worker in workers}
        self._stop.clear()
        self._started = time.monotonic()
        self._timeline, self._limits, self._wall, self._errors = [], {}, [], {}
        self._gpu_counts, self._samples = {}, 0
        self._thread = threading.Thread(target=self._run, name="power-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> PowerSummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=60)
        power = [m for sample in self._timeline if (m := _mean(gpu.power_w for gpu in sample.gpus)) is not None]
        busy = [m for sample in self._timeline if (m := _mean(gpu.busy_pct for gpu in sample.gpus)) is not None]
        return PowerSummary(
            samples=self._samples,
            gpu_count=sum(self._gpu_counts.values()),
            gpu_limit_w=statistics.mean(limits)
            if (limits := [w for caps in self._limits.values() for w in caps])
            else None,
            gpu_avg_w=statistics.mean(power) if power else None,
            gpu_max_w=max(power) if power else None,
            gpu_busy_avg_pct=statistics.mean(busy) if busy else None,
            gpu_busy_max_pct=max(busy) if busy else None,
            gpu_memory_busy_avg_pct=_mean(gpu.memory_busy_pct for sample in self._timeline for gpu in sample.gpus),
            server_avg_w=statistics.mean(self._wall) if self._wall else None,
            server_max_w=max(self._wall) if self._wall else None,
            server_unavailable=self._server_unavailable,
            errors=list(self._errors.values()),
            timeline=list(self._timeline),
            gpu_roles=dict(self._gpu_roles),
            worker_roles=dict(self._worker_roles),
            worker_gpus=dict(self._worker_gpus),
            role_worker_gpus=dict(self._role_worker_gpus),
        )
