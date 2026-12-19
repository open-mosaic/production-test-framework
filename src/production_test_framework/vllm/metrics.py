# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
A vLLM worker's Prometheus ``/metrics`` read once: how full its KV cache pool is, how many bytes of
KV cache it has moved over NIXL since it started, and what it has loaded from and saved to a
Mooncake store.
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import astuple, dataclass
from urllib.parse import urlsplit

import requests

_log = logging.getLogger(__name__)

__all__ = [
    "MetricsUnavailable",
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

_SAMPLE = re.compile(r"^([A-Za-z_:][\w:]*)(?:\{[^}]*\})?\s+(\S+)")
_STORE_SAMPLE = re.compile(r"^(vllm:mooncake_store_operation\w*)\{([^}]*)\}\s+(\S+)", re.MULTILINE)
_LABEL = re.compile(r'(\w+)="([^"]*)"')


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
            found.setdefault(match.group(1), []).append(float(match.group(2)))
        except ValueError:
            continue
    return found


def _read(url: str, timeout: float) -> str:
    try:
        response = requests.get(url, timeout=timeout)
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
