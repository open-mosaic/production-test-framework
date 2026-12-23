# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Each vLLM worker's KV cache usage, where its prompt tokens came from, its preemptions and its NIXL
KV cache transfers, and the Mooncake store they share if any, from the server metrics aiperf
scraped during the profiling phase, or that :class:`~production_test_framework.vllm.metrics.ServerMetricsRecorder`
read during a run.
"""

import json
import logging
import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlsplit

_log = logging.getLogger(__name__)

__all__ = [
    "SERVER_METRICS_FILE",
    "MooncakeStoreStats",
    "WorkerKvStats",
    "add_buckets",
    "bucket_quantile",
    "mooncake_store_stats",
    "read_server_metrics",
    "worker_kv_stats",
]

SERVER_METRICS_FILE = "server_metrics_export.json"

KV_CACHE_USAGE = "vllm:kv_cache_usage_perc"
NIXL_BYTES = "vllm:nixl_bytes_transferred"
NIXL_SECONDS = "vllm:nixl_xfer_time_seconds"
NIXL_FAILED = "vllm:nixl_num_failed_transfers"
NIXL_EXPIRED = "vllm:nixl_num_kv_expired_reqs"
PROMPT_TOKENS_BY_SOURCE = "vllm:prompt_tokens_by_source"
PREEMPTIONS = "vllm:num_preemptions"
REQUESTS = "vllm:request_success"
QUEUE_SECONDS = "vllm:request_queue_time_seconds"
PREFILL_SECONDS = "vllm:request_prefill_time_seconds"
FIRST_TOKEN_SECONDS = "vllm:time_to_first_token_seconds"
INTER_TOKEN_SECONDS = "vllm:inter_token_latency_seconds"
#: prompt_tokens_by_source's sources: found in the worker's prefix cache, received over its KV connector, or prefilled
CACHE_HIT, KV_TRANSFER, COMPUTED = "local_cache_hit", "external_kv_transfer", "local_compute"
CACHE_CONFIG = "vllm:cache_config_info"
STORE_BYTES = "vllm:mooncake_store_operation_bytes"
STORE_KEYS = "vllm:mooncake_store_operation_keys"
STORE_OPERATIONS = "vllm:mooncake_store_operation"
STORE_SECONDS = "vllm:mooncake_store_operation_time_seconds"
STORE_LOAD, STORE_SAVE = "load_get", "save_put"

#: The Mooncake master's metrics as aiperf exports them, without Prometheus's _total
MASTER_CAPACITY = "master_total_capacity_bytes"
MASTER_ALLOCATED = "master_allocated_bytes"
MASTER_KEYS = "master_key_count"
MASTER_EVICTED_KEYS = "master_evicted_key_count"
MASTER_GETS = "total_get_nums_"
MASTER_VALID_GETS = "valid_get_nums_"
MASTER_PUTS_STARTED = "master_batch_put_start_items"
MASTER_PUTS_ENDED = "master_batch_put_end_items"
MASTER_PUTS_SKIPPED = "master_batch_put_start_object_already_exists"


@dataclass(frozen=True)
class WorkerKvStats:
    """
    One worker, named by its metrics endpoint's ``host:port``: the % of its KV cache pool in use;
    its prompt tokens by where their KV cache came from; the requests it preempted for lack of KV
    cache; the requests whose KV cache expired on it; the NIXL transfers it made, pulls on decode
    or pushes on prefill, one or more per GPU for each request; what it loaded from and saved to a
    Mooncake store; the requests it finished and their summed time queued and in prefill; and its
    summed time to first token. Each time's buckets are vLLM's histogram, ``{upper bound: requests at
    or under it}``.
    """

    endpoint: str
    usage_avg_pct: float | None = None
    usage_p90_pct: float | None = None
    usage_max_pct: float | None = None
    transfers: int = 0
    bytes_transferred: float = 0.0
    transfer_seconds: float = 0.0
    failed_transfers: int = 0
    #: Counted once per GPU; None when it does not report them
    expired_kv: int | None = None
    #: Its vLLM engines, one per data parallel rank, which share its GPUs evenly
    engines: int = 1
    cached_tokens: float = 0.0
    transferred_tokens: float = 0.0
    computed_tokens: float = 0.0
    preemptions: int = 0
    store_loaded_bytes: float = 0.0
    store_load_seconds: float = 0.0
    store_saved_bytes: float = 0.0
    store_save_seconds: float = 0.0
    #: At least this many
    store_failed_loads: int = 0
    store_failed_saves: int = 0
    requests: int = 0
    queue_seconds: float = 0.0
    #: The requests vLLM timed when they finished, their time queued and their time in prefill
    timed_requests: int = 0
    prefill_seconds: float = 0.0
    #: The requests it gave a first token, and their summed time to it
    first_tokens: int = 0
    first_token_seconds: float = 0.0
    queue_buckets: Mapping[str, float] = field(default_factory=dict)
    prefill_buckets: Mapping[str, float] = field(default_factory=dict)
    first_token_buckets: Mapping[str, float] = field(default_factory=dict)
    #: The tokens it generated after each request's first, which a prefill worker never does, and their summed time
    decoded_tokens: int = 0
    inter_token_seconds: float = 0.0
    #: The tokens its GPUs' prefix cache holds, 0 when it is off, and their whole KV cache pool; None when the
    #: server does not say
    cache_tokens: int | None = None
    pool_tokens: int | None = None
    #: The bytes a token takes in the store from each of its GPUs, None when it saved nothing
    store_token_bytes: float | None = None
    #: Its store loads, saves and failures are what the run added, as a recorder counts them from its
    #: first read; aiperf's leave out each series' first, and count a failure series as one at least.
    #: None when it reports none.
    store_counts_exact: bool | None = None

    def _share(self, tokens: float) -> float | None:
        total = self.cached_tokens + self.transferred_tokens + self.computed_tokens
        return 100 * tokens / total if total > 0 else None

    @property
    def cached_pct(self) -> float | None:
        """% of its prompt tokens found in its prefix cache; None when it counted none."""
        return self._share(self.cached_tokens)

    @property
    def transferred_pct(self) -> float | None:
        return self._share(self.transferred_tokens)

    @property
    def computed_pct(self) -> float | None:
        return self._share(self.computed_tokens)

    @property
    def transfer_rate(self) -> float | None:
        """Bytes per second of transfer, over the summed time of transfers that may overlap; None without any."""
        return self.bytes_transferred / self.transfer_seconds if self.transfer_seconds > 0 else None


@dataclass(frozen=True)
class MooncakeStoreStats:
    """
    A Mooncake store over the run, from its master: the pool's bytes and keys, then what the run
    added to each counter. None for a metric the master does not report.
    """

    capacity_bytes: float | None = None
    allocated_avg_bytes: float | None = None
    allocated_max_bytes: float | None = None
    keys_avg: float | None = None
    keys_max: float | None = None
    evicted_keys: float | None = None
    gets: float | None = None
    valid_gets: float | None = None
    puts_started: float | None = None
    puts_ended: float | None = None
    #: Writes started whose key the store already had
    puts_skipped: float | None = None

    @property
    def get_hit_rate(self) -> float | None:
        return self.valid_gets / self.gets if self.gets and self.valid_gets is not None else None

    @property
    def puts_unfinished(self) -> float | None:
        """Writes started, not skipped and not ended in the run: dropped, or still in flight when it ended."""
        if self.puts_started is None or self.puts_ended is None:
            return None
        return self.puts_started - self.puts_ended - (self.puts_skipped or 0)


def _by_endpoint(metric: dict[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = {}
    for series in (metric or {}).get("series") or []:
        endpoint = urlsplit(series.get("endpoint_url") or "").netloc
        if endpoint:
            found.setdefault(endpoint, []).append(series.get("stats") or {})
    return found


def _by_label(metric: dict[str, Any] | None, label: str, stat: str = "total") -> dict[tuple[str, str], float]:
    """Each endpoint's *stat* per value of *label*, summed across its engines."""
    found: dict[tuple[str, str], float] = {}
    for series in (metric or {}).get("series") or []:
        endpoint = urlsplit(series.get("endpoint_url") or "").netloc
        value = (series.get("labels") or {}).get(label)
        if endpoint and value:
            found[endpoint, value] = found.get((endpoint, value), 0.0) + float(
                (series.get("stats") or {}).get(stat) or 0
            )
    return found


class _Cache(NamedTuple):
    prefix_tokens: int
    block_tokens: int
    pool_tokens: int


def _cache_blocks(metric: dict[str, Any] | None) -> dict[str, _Cache]:
    """Each endpoint's KV cache, its engines' added up: the prefix cache is the pool, or 0 when off."""
    found: dict[str, _Cache] = {}
    for series in (metric or {}).get("series") or []:
        endpoint = urlsplit(series.get("endpoint_url") or "").netloc
        labels = series.get("labels") or {}
        try:
            block, blocks = int(labels["block_size"]), int(labels["num_gpu_blocks"])
        except KeyError, ValueError:
            continue
        held, _, pool = found.get(endpoint, _Cache(0, 0, 0))
        prefix = blocks * block if labels.get("enable_prefix_caching") != "False" else 0
        found[endpoint] = _Cache(held + prefix, block, pool + blocks * block)
    return found


def _failed_operations(metric: dict[str, Any] | None) -> dict[tuple[str, str], int]:
    """
    Each endpoint's failed store operations: exact for a series marked ``exact``, else at least.
    vLLM adds a status's series at its first operation and aiperf counts from a series' first
    scrape, so one that counts 0 still had one.
    """
    found: dict[tuple[str, str], int] = {}
    for series in (metric or {}).get("series") or []:
        endpoint = urlsplit(series.get("endpoint_url") or "").netloc
        labels = series.get("labels") or {}
        if endpoint and labels.get("status", "ok") != "ok":
            key = endpoint, labels.get("operation", "")
            failed = int((series.get("stats") or {}).get("total") or 0)
            found[key] = found.get(key, 0) + (failed if series.get("exact") else max(1, failed))
    return found


def _exact_counts(*metrics: dict[str, Any] | None) -> dict[str, bool]:
    """Each endpoint with series of *metrics*: whether all of them are marked ``exact``."""
    found: dict[str, bool] = {}
    for metric in metrics:
        for series in (metric or {}).get("series") or []:
            endpoint = urlsplit(series.get("endpoint_url") or "").netloc
            found[endpoint] = found.get(endpoint, True) and bool(series.get("exact"))
    return found


def _pct(stats: list[dict[str, Any]], key: str, combine=statistics.mean) -> float | None:
    """*key* as a %, combined across the endpoint's engines."""
    values = [float(s[key]) for s in stats if s.get(key) is not None]
    return 100 * combine(values) if values else None


def add_buckets(maps: Iterable[Mapping[str, float]]) -> dict[str, float]:
    """Histograms' cumulative buckets added up, leaving out empty ones; {} when their bounds differ."""
    each = [buckets for buckets in maps if buckets]
    if not each or any(buckets.keys() != each[0].keys() for buckets in each):
        return {}
    return {bound: sum(buckets[bound] for buckets in each) for bound in each[0]}


def _buckets(metric: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    """Each endpoint's histogram buckets, added up across its engines."""
    found: dict[str, list[Mapping[str, float]]] = {}
    for series in (metric or {}).get("series") or []:
        if endpoint := urlsplit(series.get("endpoint_url") or "").netloc:
            found.setdefault(endpoint, []).append(series.get("buckets") or {})
    return {endpoint: add_buckets(maps) for endpoint, maps in found.items()}


def bucket_quantile(buckets: Mapping[str, float], q: float, most: float | None = None) -> float | None:
    """
    The *q* quantile of a histogram's cumulative *buckets*, as Prometheus's histogram_quantile estimates
    it: linear within the bucket it falls in, the highest finite bound in +Inf. A bucket's bound above
    *most*, the longest any observation can be, is taken as *most*. None without requests.
    """
    bounds = sorted((float(bound), count) for bound, count in buckets.items())
    if not bounds or not (total := bounds[-1][1]):
        return None
    rank, lower, below = q * total, 0.0, 0.0
    for bound, count in bounds:
        if count >= rank:
            if most is not None and bound > most:
                bound = max(most, lower)
            if math.isinf(bound):
                return lower
            if count == below:
                return bound
            return lower + (bound - lower) * (rank - below) / (count - below)
        lower, below = bound, count
    return lower  # q above 1


def _total(stats: list[dict[str, Any]], key: str) -> float:
    return sum(float(s.get(key) or 0) for s in stats)


def read_server_metrics(source: Path | Mapping[str, Any]) -> Mapping[str, Any]:
    """*source*'s metrics: what a recorder read, as it is, or an artifact directory's aiperf export."""
    if isinstance(source, Mapping):
        return source
    path = Path(source) / SERVER_METRICS_FILE
    try:
        return json.loads(path.read_text()).get("metrics") or {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, AttributeError) as exc:
        _log.warning("Could not read %s: %s", path, exc)
        return {}


def mooncake_store_stats(source: Path | Mapping[str, Any]) -> MooncakeStoreStats | None:
    """The Mooncake store's figures from *source*'s server metrics; None when no master was scraped."""
    metrics = read_server_metrics(source)
    if MASTER_CAPACITY not in metrics:
        return None

    def stat(name: str, key: str) -> float | None:
        values = [(series.get("stats") or {}).get(key) for series in (metrics.get(name) or {}).get("series") or []]
        values = [float(value) for value in values if value is not None]
        return sum(values) if values else None

    return MooncakeStoreStats(
        capacity_bytes=stat(MASTER_CAPACITY, "max"),
        allocated_avg_bytes=stat(MASTER_ALLOCATED, "avg"),
        allocated_max_bytes=stat(MASTER_ALLOCATED, "max"),
        keys_avg=stat(MASTER_KEYS, "avg"),
        keys_max=stat(MASTER_KEYS, "max"),
        evicted_keys=stat(MASTER_EVICTED_KEYS, "total"),
        gets=stat(MASTER_GETS, "total"),
        valid_gets=stat(MASTER_VALID_GETS, "total"),
        puts_started=stat(MASTER_PUTS_STARTED, "total"),
        puts_ended=stat(MASTER_PUTS_ENDED, "total"),
        puts_skipped=stat(MASTER_PUTS_SKIPPED, "total"),
    )


def worker_kv_stats(source: Path | Mapping[str, Any]) -> list[WorkerKvStats]:
    """
    Each worker's KV cache figures, by endpoint, from *source*: an artifact directory with aiperf's server
    metrics export, or the metrics a recorder read. [] without them.
    """
    metrics = read_server_metrics(source)
    usage, sent, seconds, failed, expired = (
        _by_endpoint(metrics.get(name))
        for name in (KV_CACHE_USAGE, NIXL_BYTES, NIXL_SECONDS, NIXL_FAILED, NIXL_EXPIRED)
    )
    sources = _by_label(metrics.get(PROMPT_TOKENS_BY_SOURCE), "source")
    store_bytes = _by_label(metrics.get(STORE_BYTES), "operation")
    store_failed = _failed_operations(metrics.get(STORE_OPERATIONS))
    store_seconds = _by_label(metrics.get(STORE_SECONDS), "operation", "sum")
    store_keys = _by_label(metrics.get(STORE_KEYS), "operation")
    caches = _cache_blocks(metrics.get(CACHE_CONFIG))
    exact = _exact_counts(metrics.get(STORE_BYTES), metrics.get(STORE_OPERATIONS))
    preemptions = _by_endpoint(metrics.get(PREEMPTIONS))
    requests, queued, prefilled, first = (
        _by_endpoint(metrics.get(name)) for name in (REQUESTS, QUEUE_SECONDS, PREFILL_SECONDS, FIRST_TOKEN_SECONDS)
    )
    decoded = _by_endpoint(metrics.get(INTER_TOKEN_SECONDS))
    queue_buckets, prefill_buckets, first_buckets = (
        _buckets(metrics.get(name)) for name in (QUEUE_SECONDS, PREFILL_SECONDS, FIRST_TOKEN_SECONDS)
    )
    return [
        WorkerKvStats(
            endpoint=endpoint,
            usage_avg_pct=_pct(usage.get(endpoint, []), "avg"),
            usage_p90_pct=_pct(usage.get(endpoint, []), "p90"),
            usage_max_pct=_pct(usage.get(endpoint, []), "max", max),
            transfers=int(_total(sent.get(endpoint, []), "count")),
            bytes_transferred=_total(sent.get(endpoint, []), "sum"),
            transfer_seconds=_total(seconds.get(endpoint, []), "sum"),
            failed_transfers=int(_total(failed.get(endpoint, []), "total")),
            expired_kv=int(_total(expired[endpoint], "total")) if endpoint in expired else None,
            engines=max(1, len(expired.get(endpoint, []))),
            cached_tokens=sources.get((endpoint, CACHE_HIT), 0.0),
            transferred_tokens=sources.get((endpoint, KV_TRANSFER), 0.0),
            computed_tokens=sources.get((endpoint, COMPUTED), 0.0),
            preemptions=int(_total(preemptions.get(endpoint, []), "total")),
            store_loaded_bytes=store_bytes.get((endpoint, STORE_LOAD), 0.0),
            store_load_seconds=store_seconds.get((endpoint, STORE_LOAD), 0.0),
            store_saved_bytes=store_bytes.get((endpoint, STORE_SAVE), 0.0),
            store_save_seconds=store_seconds.get((endpoint, STORE_SAVE), 0.0),
            store_failed_loads=store_failed.get((endpoint, STORE_LOAD), 0),
            store_failed_saves=store_failed.get((endpoint, STORE_SAVE), 0),
            requests=int(_total(requests.get(endpoint, []), "total")),
            queue_seconds=_total(queued.get(endpoint, []), "sum"),
            timed_requests=int(_total(queued.get(endpoint, []), "count")),
            prefill_seconds=_total(prefilled.get(endpoint, []), "sum"),
            first_tokens=int(_total(first.get(endpoint, []), "count")),
            first_token_seconds=_total(first.get(endpoint, []), "sum"),
            queue_buckets=queue_buckets.get(endpoint, {}),
            prefill_buckets=prefill_buckets.get(endpoint, {}),
            first_token_buckets=first_buckets.get(endpoint, {}),
            decoded_tokens=int(_total(decoded.get(endpoint, []), "count")),
            inter_token_seconds=_total(decoded.get(endpoint, []), "sum"),
            cache_tokens=caches[endpoint].prefix_tokens if endpoint in caches else None,
            pool_tokens=caches[endpoint].pool_tokens if endpoint in caches else None,
            store_counts_exact=exact.get(endpoint),
            store_token_bytes=(
                store_bytes.get((endpoint, STORE_SAVE), 0.0) / keys / caches[endpoint].block_tokens
                if endpoint in caches and (keys := store_keys.get((endpoint, STORE_SAVE), 0.0))
                else None
            ),
        )
        for endpoint in sorted(usage.keys() | sent.keys())
    ]
