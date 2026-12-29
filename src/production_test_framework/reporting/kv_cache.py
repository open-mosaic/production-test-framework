# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Report each vLLM worker's KV cache usage, where its prompt tokens came from and its preemptions,
NIXL KV cache transfers, and the Mooncake store the workers share or their CPU offload if any, during a run.
"""

import logging
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..agentx.power import PowerSummary
from ..agentx.server_metrics import (
    MooncakeStoreStats,
    WorkerKvStats,
    mooncake_store_stats,
    read_server_metrics,
    worker_kv_stats,
)
from ..vllm.kv_connectors import offloads
from ..vllm.metrics import StoreTransfers
from ..workload.mooncake_workload import ExpectedHitRate
from .formatting import format_number

__all__ = [
    "handoff_rows",
    "hit_rate_rows",
    "kv_cache_usage_rows",
    "kv_source_rows",
    "kv_transfer_rows",
    "mooncake_store_rows",
    "nixl_mode",
    "prefix_hit_rows",
    "report_kv_cache",
    "report_server_kv_cache",
    "worker_roles",
]

_log = logging.getLogger(__name__)

USAGE_TITLE = "vLLM KV cache usage"
USAGE_CAPTION = (
    "Each worker's prompt tokens, by where their KV cache came from: its own prefix cache (cached), its KV "
    "connector (transferred: from a prefill worker on decode, from the Mooncake store, if any, elsewhere), or "
    "its own prefill (computed). A preemption evicts a running request's KV cache for lack of room, so it is "
    "recomputed."
)
EXPIRED_CAPTION = (
    " KV expired: requests whose KV cache a prefill worker freed because its lease (kv_lease_duration, vLLM's 30 s "
    "by default, 480 s for a pull the test started) ran out before decode took it, so decode could not read it "
    "(NIXL pull) or receive it (push)."
)
TRANSFER_TITLE = "KV cache transfers (NIXL)"

TRANSFER_CAPTION = (
    "vLLM counts each transfer on the worker that makes it: decode when it pulls a request's KV cache from a "
    "prefill worker, prefill when it pushes it. Each of the worker's GPUs makes its own. Transfers overlap, so "
    "their summed time can exceed the run; GB/s per transfer is the data moved over that summed time."
)

HIT_RATE_TITLE = "KV cache hit rate by role"
HIT_RATE_CAPTION = (
    "Shares of each role's prompt tokens. The {tier} hit rate is the share of the tokens a prefill worker did "
    "not have in its own prefix cache that {source}. On decode the KV cache comes from prefill, "
    "so it is the P to D handoff and not a cache hit."
)

SOURCE_TITLE = "Prompt tokens by KV cache source"
SOURCE_CAPTION = (
    "Each role's prompt tokens, by where their KV cache came from; each role's rows add up to its prompt tokens. "
    "vLLM counts what a worker's KV connector loaded without saying from where, so the table names it by the "
    "run's setup: on decode it came from prefill, on prefill, or the server when aggregated, from the Mooncake "
    'store or from CPU offload, which a run never has both of. "-" marks a source the role does not have in this '
    "run."
)

PREFIX_HIT_TITLE = "Prefix cache hit rate, expected and measured"
PREFIX_HIT_CAPTION = (
    "Shares of all the prompt tokens of the prefill workers, or of the server when aggregated, so the store's "
    "share is lower than the store hit rate by role, which leaves out what the GPU cache had. An unlimited cache "
    "keeps every block of the replay in one place. This setup replays the same requests through caches of the "
    "run's sizes: each worker's own GPU cache, behind a round robin router, and the store they share, both "
    "dropping the least recently used blocks, the store at Mooncake's default 90% of its capacity. It leaves out "
    "time: a busy server starts requests before the blocks they share are cached, which lowers the hit rate or "
    "moves hits from the GPU cache to the store."
)
#: How the hit rate tables name a Mooncake store and CPU offload, the KV cache beyond the GPU's
STORE_TIER = {
    "tier": "store",
    "source": "the Mooncake store had",
    "column": "Mooncake store %",
    "note": "",
    "source_row": "Mooncake store",
}
CPU_OFFLOAD_TIER = {
    "tier": "CPU offload",
    "source": "it loaded from its own host memory (vLLM's OffloadingConnector)",
    "column": "CPU offload %",
    "note": (
        " With CPU offload, its column is what the workers loaded from their host memory. The setup does not model "
        "CPU offload, so it has no CPU offload share or total."
    ),
    "source_row": "CPU offload",
}
#: The KV connector rows of the prompt tokens by source table
PREFILL_SOURCE, OTHER_SOURCE = "transferred from prefill", "other KV connector"

HANDOFF_TITLE = "P to D handoff"
HANDOFF_CAPTION = (
    "The KV cache decode workers got from prefill workers over NIXL, apart from what prefill loaded from "
    "the Mooncake store. Each decode GPU has its own transfers, and vLLM pools a worker's GPUs, so the "
    "figures per GPU are means. Every GPU in a worker receives KV cache for all of the worker's prompt tokens, "
    "so those are not divided among them. A request waits for the slowest of its transfers, which vLLM does not "
    "report: with several, its time is between their mean and the request's mean time queued on decode, which "
    "includes them, or their sum if that is less."
)

STORE_TITLE = "Mooncake store"
STORE_CAPTION = (
    "From the store's master; counts are what the run added. vLLM asks the store whether a block exists before "
    "it gets it, so the master's get hit rate stays near 100% and does not say how often prompts hit: the store "
    "hit rate by role does. Writes started include those skipped because the store already had the block, or "
    "was being sent it: usually two prefill workers saving the same block at about the same time. Writes not "
    "finished were dropped, or were still in flight when the run ended. "
    "GB/s is over the summed time of loads or saves that may overlap. What workers saved includes the blocks "
    "skipped."
)
STORE_FIRST_CAPTION = " The workers' loads and saves leave out each worker's first, which starts the count."


def _pct(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "-"


def _name(endpoint: str, roles: Mapping[str, str]) -> list[str]:
    """The worker's cells: its role first when *roles* gives any, then its endpoint."""
    return [roles.get(endpoint, "-"), endpoint] if roles else [endpoint]


def _expired(worker: WorkerKvStats, gpus: int | None) -> str:
    """*worker*'s expired requests, from vLLM's count per GPU and its *gpus*; that count without them."""
    expired, engines = worker.expired_kv, worker.engines
    if expired is None:
        return "-"
    if expired and (not gpus or gpus % engines):
        return f"{expired} GPU counts"
    return _count(expired / (gpus // engines)) if expired else "0"


def kv_cache_usage_rows(
    stats: Sequence[WorkerKvStats],
    roles: Mapping[str, str] | None = None,
    gpus: Mapping[str, int] | None = None,
    expired: bool = False,
) -> list[list[str]]:
    """
    ``([role,] worker, mean, p90, max)`` % of each worker's KV cache pool in use, then its prefix
    tokens cached, transferred and computed %, and its preemptions; with *expired*, then its requests
    whose KV cache expired, using *gpus*, each worker's number of GPUs by endpoint.
    """
    return [
        [
            *_name(worker.endpoint, roles or {}),
            _pct(worker.usage_avg_pct),
            _pct(worker.usage_p90_pct),
            _pct(worker.usage_max_pct),
            _pct(worker.cached_pct),
            _pct(worker.transferred_pct),
            _pct(worker.computed_pct),
            str(worker.preemptions),
            *([_expired(worker, (gpus or {}).get(worker.endpoint))] if expired else []),
        ]
        for worker in stats
        if worker.usage_avg_pct is not None
    ]


def _transfer_row(name: list[str], transfers: int, sent: float, seconds: float, failed: int) -> list[str]:
    rate = f"{sent / seconds / 1e9:.1f}" if seconds > 0 else "-"
    return [*name, str(transfers), f"{sent / 1e9:.1f}", f"{seconds:.1f}", rate, str(failed)]


def kv_transfer_rows(stats: Sequence[WorkerKvStats], roles: Mapping[str, str] | None = None) -> list[list[str]]:
    """The workers that made a NIXL transfer, then all of them together; [] when none did."""
    moving = [worker for worker in stats if worker.transfers or worker.failed_transfers]
    if not moving:
        return []
    rows = [
        _transfer_row(
            _name(w.endpoint, roles or {}), w.transfers, w.bytes_transferred, w.transfer_seconds, w.failed_transfers
        )
        for w in moving
    ]
    if len(moving) > 1:
        rows.append(
            _transfer_row(
                ["", "all workers"] if roles else ["all workers"],
                sum(w.transfers for w in moving),
                sum(w.bytes_transferred for w in moving),
                sum(w.transfer_seconds for w in moving),
                sum(w.failed_transfers for w in moving),
            )
        )
    return rows


def worker_roles(stats: Sequence[WorkerKvStats], roles: Mapping[str, str] | None = None) -> dict[str, str]:
    """
    Each worker's role: *roles*', else, in a run with transfers, decode for a worker that generated
    tokens after a request's first, or that made transfers if none did, and prefill for the rest.
    Empty for an aggregated run.
    """
    known = {endpoint: role for endpoint, role in (roles or {}).items() if role in ("prefill", "decode")}
    if not any(worker.transfers for worker in stats):
        return known
    decodes = {w.endpoint for w in stats if w.decoded_tokens} or {w.endpoint for w in stats if w.transfers}
    return {w.endpoint: known.get(w.endpoint) or ("decode" if w.endpoint in decodes else "prefill") for w in stats}


def nixl_mode(stats: Sequence[WorkerKvStats], roles: Mapping[str, str]) -> str | None:
    """
    How the KV cache went from prefill to decode: "pull" when a decode worker made the NIXL transfers,
    which vLLM counts on the worker that makes them, "push" when only another worker did, None when none did.
    """
    if any(w.transfers for w in stats if roles.get(w.endpoint) == "decode"):
        return "pull"
    return "push" if any(w.transfers for w in stats if w.endpoint in roles) else None


def _share(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}" if whole > 0 else "-"


def _role_totals(stats: Sequence[WorkerKvStats], roles: Mapping[str, str]) -> dict[str, tuple[float, ...]]:
    """Each role's cached, transferred and computed prompt tokens, in the order its first worker comes."""
    totals: dict[str, list[float]] = {}
    for worker in stats:
        if role := roles.get(worker.endpoint):
            sums = totals.setdefault(role, [0.0, 0.0, 0.0])
            for i, tokens in enumerate((worker.cached_tokens, worker.transferred_tokens, worker.computed_tokens)):
                sums[i] += tokens
    return {role: tuple(sums) for role, sums in totals.items()}


def hit_rate_rows(stats: Sequence[WorkerKvStats], roles: Mapping[str, str], tier: bool) -> list[list[str]]:
    """
    ``(role, prompt tokens, prefix cache, tier hit rate, P to D handoff, computed)`` for each role
    in *roles*, where *tier* says the workers had a KV cache beyond the GPU's: a store or CPU offload.
    """
    rows = []
    for role, (cached, transferred, computed) in _role_totals(stats, roles).items():
        total = cached + transferred + computed
        decode = role == "decode"
        if decode:
            hit = "-"
        else:
            hit = _share(transferred, transferred + computed) if tier else "no store"
        rows.append(
            [
                role,
                format_number(total, ",.0f"),
                _share(cached, total),
                hit,
                _share(transferred, total) if decode else "-",
                _share(computed, total),
            ]
        )
    return rows


def kv_source_rows(
    stats: Sequence[WorkerKvStats], roles: Mapping[str, str], tier_source: str | None = None
) -> tuple[list[str], list[list[str]]]:
    """
    The header and rows ``(source, then tokens and % for each role in *roles*)``: the GPU prefix
    cache, the Mooncake store, CPU offload, transferred from prefill and computed, then the prompt
    tokens. *tier_source* names the run's KV cache beyond the GPU's, its tier's ``source_row``, if
    any. A worker's KV connector tokens came from prefill on decode, else from that tier (see
    :func:`offloads`); the other KV connector row holds any that a role without one counted. A
    source a role does not have is "-". No rows without roles.
    """
    totals = _role_totals(stats, roles)
    header = ["source", *(f"{role} {unit}" for role in totals for unit in ("tokens", "%"))]
    if not totals:
        return header, []

    def connector(role: str) -> str:
        return (tier_source or OTHER_SOURCE) if offloads(role) else PREFILL_SOURCE

    by_source = {
        role: {
            "GPU prefix cache": cached,
            connector(role): transferred,
            "computed": computed,
            "prompt tokens": cached + transferred + computed,
        }
        for role, (cached, transferred, computed) in totals.items()
    }

    def cells(role: str, source: str) -> list[str]:
        if (value := by_source[role].get(source)) is None:
            return ["-", "-"]
        return [format_number(value, ",.0f"), _share(value, by_source[role]["prompt tokens"])]

    other = [OTHER_SOURCE] if any(by_source[role].get(OTHER_SOURCE) for role in totals) else []
    sources = [
        "GPU prefix cache",
        STORE_TIER["source_row"],
        CPU_OFFLOAD_TIER["source_row"],
        PREFILL_SOURCE,
        *other,
        "computed",
        "prompt tokens",
    ]
    return header, [[source, *(cell for role in totals for cell in cells(role, source))] for source in sources]


def prefix_hit_rows(
    stats: Sequence[WorkerKvStats],
    expected: Callable[..., ExpectedHitRate],
    store: MooncakeStoreStats | None = None,
    gpus_per_worker: int | None = None,
    tier: bool = False,
) -> list[list[str]]:
    """
    ``(case, GPU cache %, store %, total %)`` of the prompt tokens of *stats*, the workers that
    prefill: what *expected*, :func:`expected_hit_rate` of the requests replayed, gives for an
    unlimited cache and for the workers' and *store*'s sizes, then what was measured. Without the
    sizes there is no row for them. *tier* says the workers had a KV cache beyond the GPU's: the
    store's column is what they loaded from it, which the setup's row models for a *store* alone.
    """

    def row(name: str, gpu: float | None, stored: float | None, total: float | None) -> list[str]:
        cells = (gpu, stored if store is not None or tier else None, total)
        return [name, *(_pct(None if value is None else 100 * value) for value in cells)]

    unlimited = expected(prefill_workers=1, gpu_cache_tokens=math.inf)
    rows = [row("expected, unlimited cache", None, None, unlimited.total)]
    caches = [w.cache_tokens for w in stats if w.cache_tokens is not None]
    token_bytes = [w.store_token_bytes for w in stats if w.store_token_bytes]
    store_tokens: float | None = 0
    if store is not None:
        sized = store.capacity_bytes and token_bytes and gpus_per_worker
        store_tokens = store.capacity_bytes / (statistics.mean(token_bytes) * gpus_per_worker) if sized else None
    if caches and len(caches) == len(stats) and store_tokens is not None:
        setup = expected(
            prefill_workers=len(stats), gpu_cache_tokens=statistics.mean(caches), store_cache_tokens=store_tokens
        )
        sizes = f"{len(stats)} x {statistics.mean(caches):,.0f} tokens on GPU"
        if store is not None:
            sizes += f", {store_tokens:,.0f} in the store"
        # A tier without a store is CPU offload, which the setup does not model
        beyond_gpu = (None, None) if tier and store is None else (setup.store, setup.total)
        rows.append(row(f"expected, this setup ({sizes})", setup.gpu, *beyond_gpu))
    cached, stored = sum(w.cached_tokens for w in stats), sum(w.transferred_tokens for w in stats)
    if total := cached + stored + sum(w.computed_tokens for w in stats):
        rows.append(row("measured", cached / total, stored / total, (cached + stored) / total))
    return rows


def _count(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def handoff_rows(
    stats: Sequence[WorkerKvStats], roles: Mapping[str, str], gpus_per_worker: int | None = None
) -> list[list[str]]:
    """
    The KV cache decode workers got from prefill as ``(measure, all decode GPUs, per decode GPU, per
    request)``; [] when there was none. vLLM counts the transfers on decode when it pulls and, when it
    made none, on prefill, which pushed. Without *gpus_per_worker*, the GPUs of a decode worker,
    what depends on it is "-".
    """
    decode = [w for w in stats if roles.get(w.endpoint) == "decode"]
    if not decode or not (mode := nixl_mode(stats, roles)):
        return []
    movers = decode if mode == "pull" else [w for w in stats if w.endpoint in roles]
    transfers = sum(w.transfers for w in movers)
    failed, requests = sum(w.failed_transfers for w in movers), sum(w.requests for w in decode)
    moved, seconds = sum(w.bytes_transferred for w in movers), sum(w.transfer_seconds for w in movers)
    handed = sum(w.transferred_tokens for w in decode)
    share = _share(handed, handed + sum(w.cached_tokens + w.computed_tokens for w in decode))
    share = share if share == "-" else f"{share}%"

    def per(whole: float, parts: int | None, form=_count) -> str:
        return form(whole / parts) if parts else "-"

    tokens_per_gpu, gpu_data = "-", f"{moved / transfers / 1e9:.2f} GB per transfer"
    decode_gpus = gpus_per_worker and gpus_per_worker * len(decode)
    if decode_gpus:
        tokens_per_gpu = f"{handed / len(decode):,.0f}"
        gpu_data = f"{moved / decode_gpus / 1e9:,.1f} GB, {gpu_data}"

    time = rate = request_time = request_rate = "-"
    if seconds > 0:
        mean, speed = seconds / transfers, moved / seconds / 1e9
        time, rate = f"{1000 * mean:,.1f} ms per transfer", f"{speed:.2f} GB/s per transfer"
        if requests:
            each = max(1, round(transfers / requests))
            request_time, request_rate = f"{1000 * mean:,.1f} ms", f"{each * speed:.2f} GB/s"
            if each > 1:
                longest = each * mean
                if queued := sum(w.queue_seconds for w in decode) / requests:
                    longest = max(mean, min(longest, queued))
                request_time = f"{1000 * mean:,.1f} to {1000 * longest:,.1f} ms"
                request_rate = f"{each * speed * mean / longest:.2f} to {each * speed:.2f} GB/s"
    return [
        ["successful transfers", _count(transfers), per(transfers, decode_gpus), per(transfers, requests)],
        ["failed transfers", _count(failed), per(failed, decode_gpus), per(failed, requests)],
        ["prompt tokens handed off", f"{handed:,.0f}", tokens_per_gpu, per(handed, requests, "{:,.0f}".format)],
        ["decode's prompt tokens received from prefill", share, share, share],
        ["data moved", f"{moved / 1e9:,.1f} GB", gpu_data, per(moved / 1e9, requests, "{:,.2f} GB".format)],
        ["time", "-", time, request_time],
        ["rate", "-", rate, request_rate],
    ]


def mooncake_store_rows(
    store: MooncakeStoreStats,
    stats: Sequence[WorkerKvStats] = (),
    transfers: Sequence[StoreTransfers] | None = None,
    exact: bool = False,
) -> list[list[str]]:
    """
    *store*'s figures, then what the workers loaded and saved, as ``(measure, value, unit)``: from
    *transfers*, else from *stats*. *exact* says those are what the run added; else a failure counted
    is one at least.
    """
    workers = stats if transfers is None else transfers

    def count(value: float | None) -> str:
        return "-" if value is None else format_number(value, ",.0f")

    def gigabytes(value: float | None) -> str:
        return "-" if value is None else f"{value / 1e9:,.1f}"

    def used(value: float | None) -> str:
        return "-" if value is None else _share(value, store.capacity_bytes or 0)

    rows = [
        ["capacity", gigabytes(store.capacity_bytes), "GB"],
        ["allocated, mean", gigabytes(store.allocated_avg_bytes), "GB"],
        ["allocated, max", gigabytes(store.allocated_max_bytes), "GB"],
        ["used, mean", used(store.allocated_avg_bytes), "%"],
        ["used, max", used(store.allocated_max_bytes), "%"],
        ["keys, mean", count(store.keys_avg), "keys"],
        ["keys, max", count(store.keys_max), "keys"],
        ["keys evicted", count(store.evicted_keys), "keys"],
        ["gets", count(store.gets), "keys"],
        ["gets found", count(store.valid_gets), "keys"],
        ["get hit rate (master)", _pct(None if store.get_hit_rate is None else 100 * store.get_hit_rate), "%"],
        ["writes started", count(store.puts_started), "keys"],
        ["writes finished", count(store.puts_ended), "keys"],
        ["writes skipped, already in the store", count(store.puts_skipped), "keys"],
        ["writes not finished", count(store.puts_unfinished), "keys"],
    ]
    for name, moved, seconds, failed in (
        ("loaded by workers", "store_loaded_bytes", "store_load_seconds", "store_failed_loads"),
        ("saved by workers", "store_saved_bytes", "store_save_seconds", "store_failed_saves"),
    ):
        total, spent = sum(getattr(w, moved) for w in workers), sum(getattr(w, seconds) for w in workers)
        if spent > 0:
            rows += [[name, f"{total / 1e9:,.1f}", "GB"], [f"{name}, rate", f"{total / spent / 1e9:.2f}", "GB/s"]]
        failures = sum(getattr(w, failed) for w in workers)
        if exact:
            rows.append([f"{name}, failed", f"{failures:,}", "operations"])
        elif failures:
            rows.append([f"{name}, failed", f"at least {failures:,}", "operations"])
    return rows


def report_kv_cache(
    reporter,
    stats: Sequence[WorkerKvStats],
    roles: Mapping[str, str] | None = None,
    store: MooncakeStoreStats | None = None,
    role_worker_gpus: Mapping[str, int] | None = None,
    store_transfers: Sequence[StoreTransfers] | None = None,
    expected_hits: Callable[..., ExpectedHitRate] | None = None,
    worker_gpus: Mapping[str, int] | None = None,
    cpu_offload: bool = False,
) -> None:
    """
    The KV cache usage table; for a disaggregated run, the hit rate by role, the prompt tokens by KV
    cache source, the transfers and the P to D handoff; and a Mooncake *store*'s. Nothing without
    *stats* or *store*. *cpu_offload* says the workers offloaded their KV cache to host memory, which
    the hit rates name in place of a store.
    *roles* maps a worker's ``host:port`` to its role, shown in its own column when the run is
    disaggregated; see :func:`worker_roles` for those it leaves out. *store_transfers* is what the
    workers loaded and saved, where it was read before and after the run. *role_worker_gpus* is each
    role's GPUs per worker. *expected_hits* adds the prefix cache hit rate it expects; see :func:`prefix_hit_rows`.
    *worker_gpus* is each worker's number of GPUs, by endpoint, where known.
    """
    role_worker_gpus = role_worker_gpus or {}
    roles = worker_roles(stats, roles)
    worker = ["role", "worker"] if roles else ["worker"]
    expiry = any(w.expired_kv is not None for w in stats)
    if usage := kv_cache_usage_rows(stats, roles, worker_gpus, expiry):
        reporter.table(
            [*worker, "mean %", "p90 %", "max %", "cached %", "transferred %", "computed %", "preemptions"]
            + (["KV expired"] if expiry else []),
            usage,
            title=USAGE_TITLE,
        )
        reporter.note(USAGE_CAPTION + (EXPIRED_CAPTION if expiry else ""))
    names = CPU_OFFLOAD_TIER if cpu_offload else STORE_TIER
    tier = store is not None or cpu_offload
    by_role = roles or {w.endpoint: "server" for w in stats if tier}
    if rates := hit_rate_rows(stats, by_role, tier):
        hit = f"{names['tier']} hit rate %"
        reporter.table(
            ["role", "prompt tokens", "prefix cache %", hit, "P to D handoff %", "computed %"],
            rates,
            title=HIT_RATE_TITLE,
        )
        reporter.note(HIT_RATE_CAPTION.format(**names))
        reporter.table(
            *kv_source_rows(stats, by_role, names["source_row"] if tier else None),
            title=SOURCE_TITLE,
        )
        reporter.note(SOURCE_CAPTION)
    prefill = [w for w in stats if roles.get(w.endpoint) != "decode"]
    if expected_hits is not None and prefill:
        per_worker = role_worker_gpus.get("prefill" if roles else "server")
        try:
            hits = prefix_hit_rows(prefill, expected_hits, store, per_worker, tier)
        except (OSError, ValueError) as exc:
            _log.warning("Could not estimate the prefix cache hit rate: %s", exc)
            reporter.note(f"{PREFIX_HIT_TITLE}: not estimated, since the trace could not be read ({exc}).")
        else:
            reporter.table(["", "GPU cache %", names["column"], "total %"], hits, title=PREFIX_HIT_TITLE)
            reporter.note(PREFIX_HIT_CAPTION + names["note"])
    if transfers := kv_transfer_rows(stats, roles):
        reporter.table(
            [*worker, "transfers", "GB moved", "summed transfer time (s)", "GB/s per transfer", "failed"],
            transfers,
            title=TRANSFER_TITLE,
        )
        reporter.note(TRANSFER_CAPTION)
    if handoff := handoff_rows(stats, roles, role_worker_gpus.get("decode")):
        reporter.table(["measure", "all decode GPUs", "per decode GPU", "per request"], handoff, title=HANDOFF_TITLE)
        reporter.note(HANDOFF_CAPTION)
    if store is None:
        return
    counted = [w.store_counts_exact for w in stats if w.store_counts_exact is not None]
    exact = store_transfers is not None or (bool(counted) and all(counted))
    rows = mooncake_store_rows(store, stats, store_transfers, exact)
    reporter.table(["measure", "value", "unit"], rows, title=STORE_TITLE, left={2})
    reporter.note(STORE_CAPTION if exact else STORE_CAPTION + STORE_FIRST_CAPTION)


def report_server_kv_cache(
    reporter,
    metrics: Path | Mapping[str, Any],
    power: PowerSummary | None = None,
    store_transfers: Sequence[StoreTransfers] | None = None,
    expected_hits: Callable[..., ExpectedHitRate] | None = None,
    cpu_offload: bool = False,
) -> list[WorkerKvStats]:
    """
    :func:`report_kv_cache` for the workers and the Mooncake store in *metrics*: an artifact directory
    with aiperf's server metrics export, or what a ``ServerMetricsRecorder`` read. *power* gives each
    worker's role and GPUs, as its sampler noted them. The workers' figures, for further tables.
    """
    metrics = read_server_metrics(metrics)
    workers = worker_kv_stats(metrics)
    report_kv_cache(
        reporter,
        workers,
        power.worker_roles if power else None,
        mooncake_store_stats(metrics),
        power.role_worker_gpus if power else None,
        store_transfers,
        expected_hits,
        worker_gpus=power.worker_gpus if power else None,
        cpu_offload=cpu_offload,
    )
    return workers
