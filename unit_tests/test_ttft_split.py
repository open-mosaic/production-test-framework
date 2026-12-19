# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for splitting the client's mean TTFT into vLLM's own timings."""

from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from production_test_framework.agentx.server_metrics import WorkerKvStats
from production_test_framework.reporting.ttft_split import TITLE, WITHIN, report_ttft_split, ttft_split_rows

ROLES = {"p:8100": "prefill", "d:8200": "decode"}
#: aiperf's time_to_first_token
CLIENT_4100 = {"unit": "ms", "avg": 4100.0, "p50": 3000.0, "p75": 4000.0, "p90": 6000.0, "p95": 8000.0}
CLIENT_14000 = {"unit": "ms", "avg": 14_000.0}


def _worker(
    endpoint: str, queue: float, prefill: float, ttft: float, transfers: int = 0, decoded: int = 100
) -> WorkerKvStats:
    """A worker that served 10 requests with these mean seconds and generated *decoded* tokens after their first."""
    return WorkerKvStats(
        endpoint,
        0.5,
        transfers=transfers,
        decoded_tokens=decoded,
        timed_requests=10,
        queue_seconds=10 * queue,
        prefill_seconds=10 * prefill,
        first_tokens=10,
        first_token_seconds=10 * ttft,
    )


SERVER = [_worker("s:8000", 3.0, 0.9, 4.0)]
PULL = [_worker("p:8100", 9.0, 2.5, 11.6, decoded=0), _worker("d:8200", 2.0, 0.1, 2.3, transfers=40)]
PUSH = [_worker("p:8100", 9.0, 2.5, 11.6, transfers=40, decoded=0), _worker("d:8200", 12.0, 0.1, 12.8)]


def _parts(rows: list[list[str]]) -> dict[str, tuple[str, str]]:
    counted = [row for row in rows[:-1] if not row[0].startswith(WITHIN)]
    assert sum(float(row[1].replace(",", "")) for row in counted) == float(rows[-1][1].replace(",", ""))
    return {row[0]: (row[1], row[2]) for row in rows}


def _percentiles(
    stats: list[WorkerKvStats], roles: dict[str, str], client: dict = CLIENT_14000
) -> dict[str, list[str]]:
    return {row[0]: row[3:] for row in ttft_split_rows(stats, roles, client)}


def test_aggregated_splits_the_servers_time_and_leaves_the_rest_to_http():
    assert _parts(ttft_split_rows(SERVER, {}, CLIENT_4100)) == {
        "server: waiting in its queue": ("3,000", "73.2"),
        "server: computing the prompt": ("900", "22.0"),
        "server: the rest to its first token": ("100", "2.4"),
        "the rest: router, HTTP and client": ("100", "2.4"),
        "TTFT seen by the client": ("4,100", "100.0"),
    }


def test_pull_adds_decodes_time_after_prefills():
    parts = _parts(ttft_split_rows(PULL, ROLES, CLIENT_14000))
    assert parts["decode: KV cache, queue and first token"] == ("2,300", "16.4")
    assert parts[WITHIN + "waiting for the KV cache and in its queue"] == ("2,000", "14.3")
    assert parts["the rest: router, HTTP and client"] == ("100", "0.7")


def test_push_counts_decode_only_after_prefills_first_token():
    parts = _parts(ttft_split_rows(PUSH, ROLES, CLIENT_14000))
    assert parts["decode: after prefill's first token (push)"] == ("1,200", "8.6")
    assert parts["the rest: router, HTTP and client"] == ("1,200", "8.6")
    assert not any(name.startswith(WITHIN) for name in parts)


def test_percentiles_come_from_vllms_buckets_and_from_aiperf_for_the_client():
    server = [replace(SERVER[0], queue_buckets={"1.0": 0, "5.0": 10, "+Inf": 10})]
    rows = _percentiles(server, {}, CLIENT_4100)
    assert rows["server: waiting in its queue"] == ["3,000", "4,000", "4,600", "4,800"]
    assert rows["server: computing the prompt"] == ["-"] * 4
    assert rows["server: the rest to its first token"] == rows["the rest: router, HTTP and client"] == ["-"] * 4
    assert rows["TTFT seen by the client"] == ["3,000", "4,000", "6,000", "8,000"]


def test_no_percentile_is_longer_than_the_clients_longest_ttft():
    server = [replace(SERVER[0], queue_buckets={"1.0": 0, "60.0": 10, "+Inf": 10})]
    rows = _percentiles(server, {}, {**CLIENT_4100, "max": 9000.0})
    assert rows["server: waiting in its queue"] == ["5,000", "7,000", "8,200", "8,600"]


FAST = {"1.0": 10, "3.0": 10, "+Inf": 10}


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        pytest.param({"1.0": 0, "3.0": 10, "+Inf": 10}, ["1,000", "2,000", "2,600", "2,800"], id="pooled"),
        pytest.param({}, ["500", "750", "900", "950"], id="a worker without buckets is left out"),
        pytest.param({"2.0": 0, "+Inf": 10}, ["-"] * 4, id="bounds differ"),
    ],
)
def test_pools_the_buckets_of_a_roles_workers(other, expected):
    prefills = [replace(PULL[0], queue_buckets=FAST), replace(PULL[0], endpoint="p:8101", queue_buckets=other)]
    rows = _percentiles([*prefills, PULL[1]], {**ROLES, "p:8101": "prefill"})
    assert rows["prefill: waiting in its queue"] == expected


def test_decode_pulling_has_the_percentiles_of_its_own_ttft_and_of_its_wait():
    decode = replace(
        PULL[1], first_token_buckets={"1.0": 0, "5.0": 10, "+Inf": 10}, queue_buckets={"2.0": 10, "+Inf": 10}
    )
    rows = _percentiles([PULL[0], decode], ROLES)
    assert rows["decode: KV cache, queue and first token"] == ["3,000", "4,000", "4,600", "4,800"]
    assert rows[WITHIN + "waiting for the KV cache and in its queue"][0] == "1,000"


def test_nothing_when_the_transfers_do_not_tell_the_roles_or_push_from_pull():
    assert ttft_split_rows(PULL, {}, CLIENT_14000) == []
    no_transfers = [replace(w, transfers=0) for w in PULL]
    assert ttft_split_rows(no_transfers, ROLES, CLIENT_14000) == []


def test_without_the_clients_ttft_there_is_no_rest_nor_share():
    rows = ttft_split_rows(SERVER, {}, None)
    assert rows[-1][0] == "server: the rest to its first token"
    assert {row[2] for row in rows} == {"-"}


def test_nothing_without_vllms_timings():
    assert ttft_split_rows([WorkerKvStats("s:8000", 0.5)], {}, CLIENT_4100) == []
    assert ttft_split_rows([PULL[0], WorkerKvStats("d:8200", 0.5, transfers=40)], ROLES, CLIENT_14000) == []


def test_the_report_completes_the_roles_and_adds_the_table_only_with_vllms_timings():
    reporter = MagicMock()
    report_ttft_split(reporter, PULL, None, CLIENT_14000)
    assert reporter.table.call_args.kwargs["title"] == TITLE
    reporter = MagicMock()
    report_ttft_split(reporter, [WorkerKvStats("s:8000", 0.5)], None, CLIENT_4100)
    reporter.table.assert_not_called()
