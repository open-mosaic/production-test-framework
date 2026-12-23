# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
A vLLM worker's Prometheus ``/metrics`` read once: how full its KV cache pool is, how many bytes of
KV cache it has moved over NIXL since it started, and what it has loaded from and saved to a
Mooncake store. :class:`ServerMetricsRecorder` reads servers' metrics through a run and sums them up
as aiperf's server metrics export does.
"""

import logging
import math
import re
import statistics
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass
from typing import Any
from urllib.parse import urlsplit

import requests

_log = logging.getLogger(__name__)

__all__ = [
    "MetricsUnavailable",
    "ServerMetricsRecorder",
    "StoreTransfers",
    "WorkerReading",
    "metric_values",
    "read_store_transfers",
    "store_transfers_since",
    "worker_reading",
]

KV_CACHE_USAGE = "vllm:kv_cache_usage_perc"
NIXL_BYTES_TOTAL = "vllm:nixl_bytes_transferred_sum"
STORE_BYTES_TOTAL = "vllm:mooncake_store_operation_bytes_total"
STORE_SECONDS_SUM = "vllm:mooncake_store_operation_time_seconds_sum"
STORE_OPERATIONS_TOTAL = "vllm:mooncake_store_operation_total"
STORE_LOAD, STORE_SAVE = "load_get", "save_put"

#: A sample's name, its labels' text and its value
_SAMPLE = re.compile(r"^([A-Za-z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)")
_STORE_SAMPLE = re.compile(r"^(vllm:mooncake_store_operation\w*)\{([^}]*)\}\s+(\S+)", re.MULTILINE)
_LABEL = re.compile(r'(\w+)="([^"]*)"')
_TYPE = re.compile(r"^# TYPE\s+(\S+)\s+(\w+)")
#: The samples of a histogram's family, and a counter's, past its family name
_SUFFIXES = ("_bucket", "_sum", "_count", "_total", "_created")


class MetricsUnavailable(RuntimeError):
    """A worker's metrics could not be read."""


@dataclass(frozen=True)
class WorkerReading:
    """
    One worker, named by its metrics endpoint's ``host:port``: the % of its KV cache pool in use, and
    the bytes it has moved over NIXL so far; None where it reports none.
    """

    endpoint: str
    kv_cache_usage_pct: float | None = None
    kv_bytes_transferred: float | None = None


@dataclass(frozen=True)
class StoreTransfers:
    """What a worker loaded from and saved to a Mooncake store; a failure may be of some keys only."""

    store_loaded_bytes: float = 0.0
    store_load_seconds: float = 0.0
    store_failed_loads: int = 0
    store_saved_bytes: float = 0.0
    store_save_seconds: float = 0.0
    store_failed_saves: int = 0


def metric_values(text: str) -> dict[str, list[float]]:
    """Every sample in Prometheus text *text*, by metric name, one value per label set."""
    found: dict[str, list[float]] = {}
    for line in text.splitlines():
        if (match := _SAMPLE.match(line)) is None:
            continue
        try:
            found.setdefault(match.group(1), []).append(float(match.group(3)))
        except ValueError:
            continue
    return found


def _read(url: str, timeout: float, session: requests.Session | None = None) -> str:
    try:
        response = (session or requests).get(url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise MetricsUnavailable(f"{url}: {exc}") from exc
    return response.text


def worker_reading(url: str, timeout: float = 3.0) -> WorkerReading:
    """The worker serving metrics at *url*, read once; usage is averaged across its engines."""
    values = metric_values(_read(url, timeout))
    usage = values.get(KV_CACHE_USAGE)
    moved = values.get(NIXL_BYTES_TOTAL)
    return WorkerReading(
        endpoint=urlsplit(url).netloc or url,
        kv_cache_usage_pct=100 * sum(usage) / len(usage) if usage else None,
        kv_bytes_transferred=sum(moved) if moved else None,
    )


def _store_transfers(text: str) -> StoreTransfers:
    """The worker's totals in Prometheus text *text*. vLLM adds a counter at its first use, so a missing one is 0."""
    totals: dict[tuple[str, str], float] = {}
    for name, label_text, value in _STORE_SAMPLE.findall(text):
        labels = dict(_LABEL.findall(label_text))
        if name == STORE_OPERATIONS_TOTAL and labels.get("status") == "ok":
            continue
        key = name, labels.get("operation", "")
        totals[key] = totals.get(key, 0.0) + float(value)

    def total(name: str, operation: str) -> float:
        return totals.get((name, operation), 0.0)

    return StoreTransfers(
        store_loaded_bytes=total(STORE_BYTES_TOTAL, STORE_LOAD),
        store_load_seconds=total(STORE_SECONDS_SUM, STORE_LOAD),
        store_failed_loads=int(total(STORE_OPERATIONS_TOTAL, STORE_LOAD)),
        store_saved_bytes=total(STORE_BYTES_TOTAL, STORE_SAVE),
        store_save_seconds=total(STORE_SECONDS_SUM, STORE_SAVE),
        store_failed_saves=int(total(STORE_OPERATIONS_TOTAL, STORE_SAVE)),
    )


def read_store_transfers(urls: Sequence[str], timeout: float = 10.0) -> dict[str, StoreTransfers] | None:
    """Each worker's store loads and saves since it started, by its metrics URL; None if any cannot be read."""
    try:
        return {url: _store_transfers(_read(url, timeout)) for url in urls}
    except MetricsUnavailable as exc:
        _log.warning("Could not read what the workers loaded from and saved to the store: %s", exc)
        return None


def store_transfers_since(before: dict[str, StoreTransfers] | None) -> list[StoreTransfers] | None:
    """What each worker of *before*, from :func:`read_store_transfers`, has moved since; None if unknown."""
    after = read_store_transfers(list(before)) if before is not None else None
    if before is None or after is None:
        return None
    moved = [
        StoreTransfers(*(now - then for now, then in zip(astuple(after[url]), astuple(before[url]), strict=True)))
        for url in before
    ]
    if any(value < 0 for worker in moved for value in astuple(worker)):
        _log.warning("A worker restarted during the run, so what it loaded from and saved to the store is unknown")
        return None
    return moved


#: A series: its family's name and its labels but a histogram bucket's bound
_Series = tuple[str, tuple[tuple[str, str], ...]]


def _families(text: str) -> tuple[dict[str, str], dict[_Series, Any]]:
    """
    Each metric family's type in Prometheus text *text*, named as aiperf names it (a counter without
    ``_total``), and each series' value: a number, or for a histogram ``{"count", "sum", "buckets"}``.
    A family's TYPE line comes before its samples.
    """
    kinds: dict[str, str] = {}
    values: dict[_Series, Any] = {}
    for line in text.splitlines():
        if match := _TYPE.match(line):
            name, kind = match.groups()
            kinds[name.removesuffix("_total") if kind == "counter" else name] = kind
            continue
        if (match := _SAMPLE.match(line)) is None:
            continue
        name, label_text, value = match.groups()
        family, suffix = name, ""
        if family not in kinds:
            suffix = next((end for end in _SUFFIXES if name.endswith(end) and name.removesuffix(end) in kinds), "")
            family = name.removesuffix(suffix)
        if suffix == "_created":
            continue
        labels = dict(_LABEL.findall(label_text or ""))
        bound = labels.pop("le", None)
        try:
            number = float(value)
        except ValueError:
            continue
        key = family, tuple(sorted(labels.items()))
        if kinds.get(family) != "histogram":
            values[key] = number
            continue
        histogram = values.get(key)
        if histogram is None:
            histogram = values[key] = _histogram()
        if suffix == "_bucket" and bound is not None:
            histogram["buckets"][bound] = number
        elif suffix in ("_sum", "_count"):
            histogram[suffix[1:]] = number
    return kinds, values


def _histogram() -> dict[str, Any]:
    """An empty histogram series: its count, its sum and its cumulative buckets by bound."""
    return {"count": 0.0, "sum": 0.0, "buckets": {}}


def _restarted(now: Any, then: Any) -> bool:
    """Whether a counter's or a histogram's series went down between two reads, as when its server restarted."""
    if not isinstance(now, dict):
        return now < then
    return (
        now["count"] < then["count"]
        or now["sum"] < then["sum"]
        or any(n < then["buckets"].get(bound, 0.0) for bound, n in now["buckets"].items())
    )


def _add(total: Any, now: Any, then: Any) -> Any:
    """
    *total* plus what a series added from *then* to *now*: all of *now* when *then* is None. A
    histogram's *total* is updated in place.
    """
    if not isinstance(now, dict):
        return (total or 0.0) + now - (then or 0.0)
    total, then = total or _histogram(), then or _histogram()
    for bound, n in now["buckets"].items():
        total["buckets"][bound] = total["buckets"].get(bound, 0.0) + n - then["buckets"].get(bound, 0.0)
    total["count"] += now["count"] - then["count"]
    total["sum"] += now["sum"] - then["sum"]
    return total


class ServerMetricsRecorder:
    """
    The Prometheus metrics at *urls*, read at once every *interval* seconds from :meth:`start` to
    :meth:`stop`, summed up as aiperf's server metrics export has them: each gauge's mean, p90 and max
    over the reads from :meth:`begin_gauges`, else from :meth:`start`, and what each counter and
    histogram added, read after read. A series that goes down restarts its count from 0, and a series
    a server first reports after the start counts from 0. A server that did not answer at the start
    counts from its first answer, so its counts may leave out some of the run's; each counter and
    histogram series is marked ``exact`` when its server answered at the start. A server that never
    answers has no series.
    """

    def __init__(self, urls: Sequence[str], interval: float = 5.0, timeout: float = 3.0):
        self.urls = tuple(urls)
        self.interval = interval
        self.timeout = timeout
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._sessions: dict[str, requests.Session] = {}
        self._reset()

    def _reset(self) -> None:
        #: The servers that answered at the start, once it is over
        self._on_time: set[str] | None = None
        self._last: dict[str, dict[_Series, Any]] = {}
        self._totals: dict[str, dict[_Series, Any]] = {}
        self._gauges: dict[tuple[str, _Series], list[float]] = {}

    def _fetch(self, url: str) -> tuple[dict[str, str], dict[_Series, Any]] | None:
        try:
            return _families(_read(url, self.timeout, self._sessions[url]))
        except MetricsUnavailable as exc:
            _log.debug("Could not read %s: %s", url, exc)
            return None

    def read(self) -> None:
        """Read every url once, now, all at the same time; between :meth:`start` and :meth:`stop`."""
        self._read_with(self._pool)

    def _read_with(self, pool: ThreadPoolExecutor) -> None:
        """Read every url once on *pool*, and keep what was read if *pool* is still this run's."""
        reads = list(pool.map(self._fetch, self.urls))
        with self._lock:
            if pool is not self._pool:
                return
            for url, found in zip(self.urls, reads, strict=True):
                if found is not None:
                    self._take(url, *found)

    def _take(self, url: str, kinds: dict[str, str], values: dict[_Series, Any]) -> None:
        # The first answer is the baseline: at the start, or later from a server that missed it
        baseline = url not in self._last
        if baseline and self._on_time is not None:
            _log.warning("%s did not answer at the start, so its counts start from its first answer", url)
        last, totals = self._last.setdefault(url, {}), self._totals.setdefault(url, {})
        for key, value in values.items():
            if kinds.get(key[0]) not in ("counter", "histogram"):
                self._gauges.setdefault((url, key), []).append(value)
                continue
            if not baseline:
                then = last.get(key)
                if then is not None and _restarted(value, then):
                    then = None
                totals[key] = _add(totals.get(key), value, then)
            last[key] = value

    def _run(self, started: float, pool: ThreadPoolExecutor, stop: threading.Event) -> None:
        """
        Read on *pool* at each interval's mark after *started* until *stop* is set; a read that overran
        skips the marks it missed. A read left over from a run since closed keeps nothing.
        """
        due = started + self.interval
        while not stop.wait(max(0.0, due - time.monotonic())):
            try:
                self._read_with(pool)
            except RuntimeError:  # the pool was shut down
                return
            due = started + self.interval * (math.floor((time.monotonic() - started) / self.interval) + 1)

    def _close(self, final_read: bool = False) -> None:
        """Stop reading at intervals, read once more if *final_read*, and close the sessions and their threads."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=60)
            if self._thread.is_alive():
                _log.warning("A read of the servers' metrics is still running; what it reads is not kept")
            self._thread = None
        try:
            if final_read:
                self.read()
        finally:
            if self._pool is not None:
                self._pool.shutdown()
                self._pool = None
            for session in self._sessions.values():
                session.close()
            self._sessions = {}

    def close(self) -> None:
        """Stop reading, without a last read or a result, as when the run failed; :meth:`stop` does nothing after it."""
        self._close()

    def start(self) -> None:
        """Read the metrics afresh: once now, the counters' baseline, then every interval until :meth:`stop`."""
        self._close()
        with self._lock:
            self._reset()
        self._stop = threading.Event()
        self._sessions = {url: requests.Session() for url in self.urls}
        self._pool = ThreadPoolExecutor(max_workers=max(1, len(self.urls)), thread_name_prefix="server-metrics")
        started = time.monotonic()
        try:
            self.read()
        except BaseException:
            self._close()
            raise
        with self._lock:
            self._on_time = set(self._last)
        args = started, self._pool, self._stop
        self._thread = threading.Thread(target=self._run, args=args, name="server-metrics", daemon=True)
        self._thread.start()

    def begin_gauges(self) -> None:
        """Leave the gauges read so far out of their figures, such as those read before the load started."""
        with self._lock:
            self._gauges = {}

    def stop(self) -> dict[str, Any]:
        """Read once more and stop; what was read, as the ``metrics`` of aiperf's server metrics export."""
        if self._pool is None:
            return {}
        self._close(final_read=True)
        metrics: dict[str, Any] = {}

        def add(family: str, url: str, labels: tuple, **parts: Any) -> None:
            series = {"endpoint_url": url, "labels": dict(labels), **parts}
            metrics.setdefault(family, {"series": []})["series"].append(series)

        for url, totals in self._totals.items():
            exact = url in self._on_time
            for (family, labels), total in totals.items():
                if isinstance(total, dict):
                    stats = {"count": total["count"], "sum": total["sum"]}
                    add(family, url, labels, stats=stats, buckets=total["buckets"], exact=exact)
                else:
                    add(family, url, labels, stats={"total": total}, exact=exact)
        for (url, (family, labels)), read in self._gauges.items():
            p90 = statistics.quantiles(read, n=10, method="inclusive")[-1] if len(read) > 1 else read[0]
            add(family, url, labels, stats={"avg": statistics.mean(read), "p90": p90, "max": max(read)})
        return metrics
