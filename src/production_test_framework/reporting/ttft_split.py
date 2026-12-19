# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""Split the mean TTFT the client saw into the parts vLLM's own timings give, by role."""

from collections.abc import Mapping, Sequence
from typing import Any

from ..agentx.server_metrics import WorkerKvStats, add_buckets, bucket_quantile
from .formatting import convert_time, format_number
from .kv_cache import _share, nixl_mode, worker_roles

__all__ = ["PERCENTILES", "WITHIN", "report_ttft_split", "ttft_split_rows"]

TITLE = "Where TTFT goes"
PERCENTILES = (50, 75, 90, 95)
#: Starts the name of a row that is part of the row above it, so not added again to the client's TTFT
WITHIN = "  of which: "
CAPTION = (
    "The means add up to the client's: vLLM gives each worker's timings as a sum and a count. Percentiles do "
    "not add up, since the slowest requests of one part are not those of another. They are estimates from "
    "vLLM's histogram buckets, pooled over the workers of a role, with no bucket reaching past the client's "
    "longest TTFT, and are exact for the client, from aiperf. "
    "A part that is the difference of two timings has none. "
    "Prefill's queue is the time a request waited before it was scheduled, and its first token includes "
    "tokenizing and scheduling. With NIXL pull the router sends a request to decode once prefill has answered, "
    "so decode's time follows prefill's; the row under it is the part spent waiting for the KV cache and in "
    "decode's queue. With push the router sends it to both at once, so decode's time includes prefill: the "
    "decode row is what it added after prefill's first token. The rest is the router, HTTP and the client, "
    "and any difference between the requests aiperf timed and those vLLM counted, which can make it negative."
)


def _mean(workers: Sequence[WorkerKvStats], seconds: str, count: str) -> float | None:
    total = sum(getattr(w, count) for w in workers)
    return sum(getattr(w, seconds) for w in workers) / total if total else None


def _pooled(workers: Sequence[WorkerKvStats], buckets: str) -> dict[str, float]:
    return add_buckets(getattr(w, buckets) for w in workers)


def _seconds(value: Any, unit: str) -> float | None:
    """*value* in *unit* as seconds, None when it is not a number."""
    seconds = convert_time(value, unit, "s")
    return seconds if isinstance(seconds, int | float) and not isinstance(seconds, bool) else None


def _ms(seconds: float | None) -> str:
    return format_number(convert_time(seconds, "s"), ",.0f")


def ttft_split_rows(
    stats: Sequence[WorkerKvStats], roles: Mapping[str, str], client: Mapping[str, Any] | None
) -> list[list[str]]:
    """
    ``(part, mean ms, % of TTFT, P50 ... P95 ms)`` of the client's TTFT, *client* being aiperf's
    time_to_first_token: prefill's queue, compute and the rest to its first token, then decode's part,
    then the rest. A row named from :data:`WITHIN` is part of the row above it. *roles* is each
    worker's role, from :func:`worker_roles`, empty when the run is aggregated. [] without vLLM's
    timings, and in a disaggregated run whose roles, or whether prefill pushed or decode pulled, the
    NIXL transfers do not tell.
    """
    # A worker that gave first tokens but never decoded is a prefill worker, so the run is not aggregated
    if not roles and any(w.first_tokens and not w.decoded_tokens for w in stats):
        return []
    decode = [w for w in stats if roles.get(w.endpoint) == "decode"]
    prefills = [w for w in stats if roles.get(w.endpoint) != "decode"]
    mode = nixl_mode(stats, roles)
    queue = _mean(prefills, "queue_seconds", "timed_requests")
    prefill = _mean(prefills, "prefill_seconds", "timed_requests")
    prefill_ttft = _mean(prefills, "first_token_seconds", "first_tokens")
    decode_queue = _mean(decode, "queue_seconds", "timed_requests")
    decode_ttft = _mean(decode, "first_token_seconds", "first_tokens")
    if None in (queue, prefill, prefill_ttft) or (decode and None in (mode, decode_queue, decode_ttft)):
        return []
    role = "prefill" if decode else "server"
    # (part, mean seconds, the histogram buckets of its own timing, or {} when it is a difference)
    parts = [
        (f"{role}: waiting in its queue", queue, _pooled(prefills, "queue_buckets")),
        (f"{role}: computing the prompt", prefill, _pooled(prefills, "prefill_buckets")),
        (f"{role}: the rest to its first token", prefill_ttft - queue - prefill, {}),
    ]
    if mode == "pull":
        parts += [
            ("decode: KV cache, queue and first token", decode_ttft, _pooled(decode, "first_token_buckets")),
            (WITHIN + "waiting for the KV cache and in its queue", decode_queue, _pooled(decode, "queue_buckets")),
        ]
    elif decode:
        parts.append(("decode: after prefill's first token (push)", decode_ttft - prefill_ttft, {}))
    client = client or {}
    unit = str(client.get("unit", ""))
    longest = _seconds(client.get("max"), unit)
    lines = [
        (name, mean, [bucket_quantile(buckets, p / 100, longest) for p in PERCENTILES]) for name, mean, buckets in parts
    ]
    if (total := _seconds(client.get("avg"), unit)) is not None:
        served = sum(mean for name, mean, _ in parts if not name.startswith(WITHIN))
        lines += [
            ("the rest: router, HTTP and client", total - served, [None] * len(PERCENTILES)),
            ("TTFT seen by the client", total, [_seconds(client.get(f"p{p}"), unit) for p in PERCENTILES]),
        ]
    return [[name, _ms(mean), _share(mean, total or 0), *map(_ms, quantiles)] for name, mean, quantiles in lines]


def report_ttft_split(
    reporter, stats: Sequence[WorkerKvStats], roles: Mapping[str, str] | None, client: Mapping[str, Any] | None
) -> None:
    """The table of :func:`ttft_split_rows`, *roles* completed by :func:`worker_roles`; nothing without timings."""
    if rows := ttft_split_rows(stats, worker_roles(stats, roles), client):
        header = ["part of TTFT", "mean (ms)", "% of TTFT", *(f"P{p} (ms)" for p in PERCENTILES)]
        reporter.table(header, rows, title=TITLE)
        reporter.note(CAPTION)
