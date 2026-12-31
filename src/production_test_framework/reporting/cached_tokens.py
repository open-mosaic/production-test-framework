# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Time to first token against the prompt tokens each request found cached, from the usage the server
returned with every answer of an aiperf run.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .charts import scatter_figure
from .formatting import format_number
from .sessions import percentile

__all__ = [
    "CachedRequest",
    "cached_requests",
    "cached_share",
    "cached_ttft_figure",
    "cached_ttft_rows",
    "grouped_ttft_rows",
    "report_cached_ttft",
    "report_grouped_ttft",
]

TITLE = "TTFT by cached prompt tokens"
NO_USAGE = (
    "TTFT by cached prompt tokens: the server reported no cached tokens for any request. Start vLLM with "
    "--enable-prompt-tokens-details and --enable-force-include-usage."
)


@dataclass(frozen=True)
class CachedRequest:
    """A finished request: seconds into the run it was sent, TTFT in ms, prompt and cached tokens, and session."""

    sent_s: float
    ttft_ms: float
    prompt_tokens: int
    cached_tokens: int
    session: str = ""


def _cached_request(line: str) -> tuple[int, float, int, int | None, str] | None:
    """``(sent ns, TTFT, prompt, cached tokens, session)`` of a profiling record that reported usage, else None."""
    try:
        record = json.loads(line)
        meta, metrics = record.get("metadata") or {}, record.get("metrics") or {}
        values = [
            (metrics.get(name) or {}).get("value")
            for name in ("time_to_first_token", "usage_prompt_tokens", "usage_prompt_cache_read_tokens")
        ]
        sent = meta.get("request_start_ns")
        if meta.get("benchmark_phase") == "warmup" or None in (sent, *values[:2]):
            return None
        return int(sent), float(values[0]), int(values[1]), values[2], str(meta.get("conversation_id") or "")
    except ValueError, TypeError, AttributeError:
        return None


def cached_requests(profile_export: Path) -> list[CachedRequest]:
    """
    The requests of an aiperf ``profile_export.jsonl`` that reported usage, without warmup and
    lines that do not parse, such as one an interrupted run cut short. [] when it is unreadable, or
    when no request reported a cached token count: then the server does not report them, as older
    vLLMs leave the count out of a miss but not of a hit.
    """
    found: list[tuple[int, float, int, int | None, str]] = []
    try:
        with profile_export.open(encoding="utf-8") as lines:
            for line in lines:
                if line.strip() and (request := _cached_request(line)):
                    found.append(request)
    except OSError:
        return []
    if all(cached is None for *_, cached, _ in found):
        return []
    start = min(sent for sent, *_ in found)
    return [
        CachedRequest((sent - start) / 1e9, ttft, prompt, int(cached or 0), session)
        for sent, ttft, prompt, cached, session in found
    ]


def cached_share(requests: Sequence[CachedRequest]) -> float | None:
    """The share of the *requests*' prompt tokens they found cached; None without prompt tokens."""
    prompt = sum(request.prompt_tokens for request in requests)
    return sum(request.cached_tokens for request in requests) / prompt if prompt else None


def cached_ttft_rows(requests: Sequence[CachedRequest], block: int) -> list[list[str]]:
    """
    ``(cached tokens, requests, mean prompt, mean cached, TTFT p50, p90)`` for the requests with no
    cached tokens, at most one *block*, and more. One block is often a system prompt all requests share.
    """
    groups = (
        ("none (miss)", [r for r in requests if r.cached_tokens == 0]),
        (f"up to {block}", [r for r in requests if 0 < r.cached_tokens <= block]),
        (f"over {block}", [r for r in requests if r.cached_tokens > block]),
    )
    rows = []
    for label, group in groups:
        ttfts = [r.ttft_ms for r in group]
        means = [
            format_number(sum(values) / len(values), ",.0f") if values else "-"
            for values in ([r.prompt_tokens for r in group], [r.cached_tokens for r in group])
        ]
        quantiles = [
            "-" if (value := percentile(ttfts, q)) is None else format_number(value, ",.0f") for q in (0.5, 0.9)
        ]
        rows.append([label, f"{len(group):,}", *means, *quantiles])
    return rows


def cached_ttft_figure(requests: Sequence[CachedRequest], block: int) -> str:
    """Each request's TTFT by when it was sent and by its cached tokens, those over one *block* marked."""
    return scatter_figure(
        [
            (
                f"TTFT by {name}",
                unit,
                "s",
                [
                    (
                        x(r),
                        r.ttft_ms / 1000,
                        f"{r.cached_tokens:,} of {r.prompt_tokens:,} cached",
                        r.cached_tokens > block,
                    )
                    for r in requests
                ],
                title,
                "TTFT (s)",
            )
            for name, unit, title, x in (
                ("when sent", "min", "minutes into the run", lambda r: r.sent_s / 60),
                ("cached tokens", "tokens", "cached prompt tokens", lambda r: float(r.cached_tokens)),
            )
        ],
        legend=(f"over {block} tokens cached", f"{block} or fewer"),
    )


def report_cached_ttft(reporter, profile_export: Path, block: int) -> None:
    """The TTFT table and figure, or how to have the server report cached tokens when it did not."""
    requests = cached_requests(profile_export)
    if not requests:
        reporter.note(NO_USAGE)
        return
    reporter.table(
        ["cached tokens", "requests", "prompt tokens, mean", "cached tokens, mean", "TTFT p50 (ms)", "TTFT p90 (ms)"],
        cached_ttft_rows(requests, block),
        title=TITLE,
    )
    reporter.note(
        "TTFT includes time queued, which depends on when a request was sent: compare requests sent together, "
        "in the plot by when sent."
    )
    reporter.figure(cached_ttft_figure(requests, block), title=f"{TITLE}, per request", data_tables=(TITLE,))


def grouped_ttft_rows(
    requests: Sequence[CachedRequest], group_of: Callable[[str], str], reusable: Mapping[str, float | None]
) -> list[list[str]]:
    """
    One row per group of *reusable*, the share of its prompt tokens an earlier request sent, then the share
    found cached. *group_of* names the group of a request's session.
    """
    rows = []
    for group, share in reusable.items():
        found = [request for request in requests if group_of(request.session) == group]
        if not found:
            continue
        prompt = sum(request.prompt_tokens for request in found)
        cached = sum(request.cached_tokens for request in found)
        ttfts = [request.ttft_ms for request in found]
        rows.append(
            [
                group,
                format_number(len(found)),
                format_number(round(prompt / len(found))),
                "-" if share is None else f"{share:.1%}",
                f"{cached / prompt:.1%}" if prompt else "-",
                *(format_number(round(percentile(ttfts, q) or 0)) for q in (0.5, 0.9)),
            ]
        )
    return rows


def report_grouped_ttft(
    reporter, profile_export: Path, label: str, group_of: Callable[[str], str], reusable: Mapping[str, float | None]
) -> None:
    """A table of cached prompt tokens and TTFT by *label*, or how to have the server report cached tokens."""
    requests = cached_requests(profile_export)
    if not requests:
        reporter.note(NO_USAGE)
        return
    reporter.table(
        [label, "requests", "prompt tokens, mean", "reusable", "cached", "TTFT p50 (ms)", "TTFT p90 (ms)"],
        grouped_ttft_rows(requests, group_of, reusable),
        title=f"Cached prompt tokens and TTFT by {label}",
    )
