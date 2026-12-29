# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the vLLM workers' KV cache usage and transfers."""

import json
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest

from production_test_framework.agentx.power import PowerSummary
from production_test_framework.agentx.server_metrics import (
    SERVER_METRICS_FILE,
    MooncakeStoreStats,
    WorkerKvStats,
    add_buckets,
    bucket_quantile,
    mooncake_store_stats,
    worker_kv_stats,
)
from production_test_framework.reporting.kv_cache import (
    EXPIRED_CAPTION,
    HANDOFF_TITLE,
    HIT_RATE_TITLE,
    PREFIX_HIT_TITLE,
    SOURCE_TITLE,
    STORE_FIRST_CAPTION,
    STORE_TITLE,
    TRANSFER_TITLE,
    USAGE_CAPTION,
    USAGE_TITLE,
    handoff_rows,
    hit_rate_rows,
    kv_cache_usage_rows,
    kv_source_rows,
    kv_transfer_rows,
    mooncake_store_rows,
    prefix_hit_rows,
    report_kv_cache,
    report_server_kv_cache,
    worker_roles,
)
from production_test_framework.vllm.metrics import StoreTransfers
from production_test_framework.vllm.mooncake_store import MooncakeStore, master_capacity
from production_test_framework.workload.mooncake_workload import ExpectedHitRate

#: What vLLM counts on the worker that makes the NIXL transfers
NIXL_FIELDS = ("transfers", "bytes_transferred", "transfer_seconds", "failed_transfers")

PREFILL = "http://node:8100/metrics"
DECODE = "http://node:8200/metrics"


def _series(url: str, **stats) -> dict:
    return {"endpoint_url": url, "labels": {"engine": "0"}, "stats": stats}


def _export(tmp_path, metrics: dict):
    (tmp_path / SERVER_METRICS_FILE).write_text(json.dumps({"metrics": metrics, "warmup_metrics": {"ignored": {}}}))
    return tmp_path


DISAGG = {
    "vllm:kv_cache_usage_perc": {
        "series": [_series(PREFILL, avg=0.2, p90=0.7, max=0.75), _series(DECODE, avg=0.3, p90=0.83, max=0.9986)]
    },
    "vllm:nixl_bytes_transferred": {"series": [_series(PREFILL, count=0), _series(DECODE, count=30, sum=9.0e10)]},
    "vllm:nixl_xfer_time_seconds": {"series": [_series(PREFILL, count=0), _series(DECODE, count=30, sum=4.5)]},
    "vllm:nixl_num_failed_transfers": {"series": [_series(PREFILL, total=0.0), _series(DECODE, total=1.0)]},
    "vllm:prompt_tokens_by_source": {
        "series": [
            {**_series(url, total=total), "labels": {"engine": "0", "source": source}}
            for url, source, total in (
                (PREFILL, "local_cache_hit", 250.0),
                (PREFILL, "local_compute", 750.0),
                (PREFILL, "external_kv_transfer", 0.0),
                (DECODE, "external_kv_transfer", 900.0),
                (DECODE, "local_cache_hit", 99.0),
                (DECODE, "local_compute", 1.0),
            )
        ]
    },
    "vllm:num_preemptions": {"series": [_series(PREFILL, total=0.0), _series(DECODE, total=3.0)]},
    "vllm:inter_token_latency_seconds": {"series": [_series(PREFILL, count=0), _series(DECODE, count=500, sum=9.0)]},
}


class TestWorkerKvStats:
    def test_reads_usage_and_transfers_by_endpoint(self, tmp_path):
        prefill, decode = worker_kv_stats(_export(tmp_path, DISAGG))
        assert prefill == WorkerKvStats("node:8100", 20.0, 70.0, 75.0, cached_tokens=250.0, computed_tokens=750.0)
        assert (prefill.cached_pct, prefill.transferred_pct, prefill.computed_pct) == (25.0, 0.0, 75.0)
        assert (decode.cached_pct, decode.transferred_pct, decode.computed_pct, decode.preemptions) == (
            9.9,
            90.0,
            0.1,
            3,
        )
        assert WorkerKvStats("node:8100").cached_pct is None
        assert (decode.endpoint, decode.transfers, decode.bytes_transferred, decode.failed_transfers) == (
            "node:8200",
            30,
            9.0e10,
            1,
        )
        assert decode.usage_max_pct == pytest.approx(99.86)
        assert decode.transfer_rate == pytest.approx(2.0e10)
        assert (decode.decoded_tokens, decode.inter_token_seconds) == (500, 9.0)

    def test_averages_engines_but_keeps_the_highest_max(self, tmp_path):
        usage = {"series": [_series(PREFILL, avg=0.2, max=0.5), _series(PREFILL, avg=0.4, max=0.9)]}
        (worker,) = worker_kv_stats(_export(tmp_path, {"vllm:kv_cache_usage_perc": usage}))
        assert (worker.usage_avg_pct, worker.usage_max_pct) == (pytest.approx(30.0), pytest.approx(90.0))

    def test_no_export_or_a_broken_one_gives_nothing(self, tmp_path):
        assert worker_kv_stats(tmp_path) == []
        (tmp_path / SERVER_METRICS_FILE).write_text("{not json")
        assert worker_kv_stats(tmp_path) == []

    def test_no_transfer_time_has_no_rate(self):
        assert WorkerKvStats("node:8100").transfer_rate is None

    def test_reads_the_time_queued_in_prefill_and_to_the_first_token(self, tmp_path):
        engine = {**_series(PREFILL, count=2, sum=1.0), "buckets": {"1.0": 1, "+Inf": 2}}
        metrics = {
            "vllm:kv_cache_usage_perc": {"series": [_series(PREFILL, avg=0.5)]},
            "vllm:request_queue_time_seconds": {"series": [engine, engine]},
            "vllm:request_prefill_time_seconds": {"series": [_series(PREFILL, count=4, sum=6.0)]},
            "vllm:time_to_first_token_seconds": {"series": [_series(PREFILL, count=5, sum=20.0)]},
        }
        [worker] = worker_kv_stats(_export(tmp_path, metrics))
        assert (worker.timed_requests, worker.queue_seconds, worker.prefill_seconds) == (4, 2.0, 6.0)
        assert (worker.first_tokens, worker.first_token_seconds) == (5, 20.0)
        assert worker.queue_buckets == {"1.0": 2, "+Inf": 4}

    @pytest.mark.parametrize(
        ("q", "expected"), [(0.5, 1.75), (0.25, 1.125), (0.2, 1.0), (0.1, 0.5), (0.9, 2.0), (1.0, 2.0)]
    )
    def test_estimates_a_quantile_from_the_buckets_as_prometheus_does(self, q, expected):
        assert bucket_quantile({"2.0": 6, "1.0": 2, "+Inf": 10}, q) == pytest.approx(expected)

    @pytest.mark.parametrize(("q", "expected"), [(0.5, 1.75), (0.9, 2.375), (1.0, 2.5)])
    def test_takes_a_bound_above_the_longest_observation_as_the_longest(self, q, expected):
        assert bucket_quantile({"1.0": 2, "2.0": 6, "8.0": 10, "+Inf": 10}, q, most=2.5) == pytest.approx(expected)
        assert bucket_quantile({"1.0": 2, "+Inf": 10}, q, most=2.5) == pytest.approx(1.0 + 1.5 * (q * 10 - 2) / 8)

    def test_adds_up_buckets_with_the_same_bounds_only(self):
        assert add_buckets([{"1.0": 1, "+Inf": 2}, {}, {"1.0": 3, "+Inf": 3}]) == {"1.0": 4, "+Inf": 5}
        assert add_buckets([{"1.0": 1, "+Inf": 2}, {"2.0": 1, "+Inf": 2}]) == {}
        assert add_buckets([]) == {}

    def test_no_quantile_without_requests(self):
        assert bucket_quantile({}, 0.5) is None
        assert bucket_quantile({"1.0": 0, "+Inf": 0}, 0.5) is None


class TestExpiredKv:
    """Requests whose KV cache prefill freed when the lease ran out: vLLM counts each once per GPU."""

    EXPIRED = {
        **DISAGG,
        "vllm:nixl_num_kv_expired_reqs": {"series": [_series(PREFILL, total=12.0), _series(DECODE, total=0.0)]},
    }
    ROLES = {"node:8100": "prefill", "node:8200": "decode"}

    def test_reads_each_workers_count_and_none_without_the_metric(self, tmp_path):
        assert [w.expired_kv for w in worker_kv_stats(_export(tmp_path, self.EXPIRED))] == [12, 0]
        assert [w.expired_kv for w in worker_kv_stats(_export(tmp_path, DISAGG))] == [None, None]
        two = {**DISAGG, "vllm:nixl_num_kv_expired_reqs": {"series": [_series(PREFILL, total=4.0)] * 2}}
        assert [(w.expired_kv, w.engines) for w in worker_kv_stats(_export(tmp_path, two))][0] == (8, 2)

    def test_counts_requests_with_the_workers_gpus_else_gpu_counts(self, tmp_path):
        stats = worker_kv_stats(_export(tmp_path, self.EXPIRED))
        gpus = {"node:8100": 4, "node:8200": 4}
        assert [row[-1] for row in kv_cache_usage_rows(stats, self.ROLES, gpus, True)] == ["3", "0"]
        assert [row[-1] for row in kv_cache_usage_rows(stats, self.ROLES, expired=True)] == ["12 GPU counts", "0"]

    def test_each_data_parallel_engine_counts_on_its_own_gpus(self):
        worker = WorkerKvStats("node:8100", 1.0, expired_kv=10, engines=2)
        assert [row[-1] for row in kv_cache_usage_rows([worker], {}, {"node:8100": 4}, True)] == ["5"]
        assert [row[-1] for row in kv_cache_usage_rows([worker], {}, {"node:8100": 3}, True)] == ["10 GPU counts"]

    @pytest.mark.parametrize("shown", [True, False])
    def test_the_report_adds_the_column_and_its_caption_only_when_reported(self, tmp_path, shown):
        reporter = MagicMock()
        report_kv_cache(reporter, worker_kv_stats(_export(tmp_path, self.EXPIRED if shown else DISAGG)), self.ROLES)
        header, rows = reporter.table.call_args_list[0].args
        caption = reporter.note.call_args_list[0].args[0]
        assert ("KV expired" in header, EXPIRED_CAPTION in caption) == (shown, shown)


class TestKvCacheReport:
    def test_usage_rows_are_percent_to_one_decimal(self, tmp_path):
        assert kv_cache_usage_rows(worker_kv_stats(_export(tmp_path, DISAGG))) == [
            ["node:8100", "20.0", "70.0", "75.0", "25.0", "0.0", "75.0", "0"],
            ["node:8200", "30.0", "83.0", "99.9", "9.9", "90.0", "0.1", "3"],
        ]

    def test_transfer_rows_skip_workers_that_moved_nothing(self, tmp_path):
        assert kv_transfer_rows(worker_kv_stats(_export(tmp_path, DISAGG))) == [
            ["node:8200", "30", "90.0", "4.5", "20.0", "1"]
        ]

    def test_several_decode_workers_get_a_total_row(self):
        stats = [
            WorkerKvStats(f"node:820{i}", transfers=10, bytes_transferred=2e10, transfer_seconds=1) for i in (0, 1)
        ]
        assert kv_transfer_rows(stats)[-1] == ["all workers", "20", "40.0", "2.0", "20.0", "0"]

    def test_an_aggregated_run_gets_only_the_usage_table(self, tmp_path):
        reporter = MagicMock()
        usage = {"vllm:kv_cache_usage_perc": DISAGG["vllm:kv_cache_usage_perc"]}
        report_kv_cache(reporter, worker_kv_stats(_export(tmp_path, usage)))
        assert [call.kwargs["title"] for call in reporter.table.call_args_list] == [USAGE_TITLE]
        assert [call.args[0] for call in reporter.note.call_args_list] == [USAGE_CAPTION]

    def test_a_disaggregated_run_gets_the_transfers_and_the_handoff(self, tmp_path):
        reporter = MagicMock()
        report_kv_cache(reporter, worker_kv_stats(_export(tmp_path, DISAGG)))
        assert [call.kwargs["title"] for call in reporter.table.call_args_list] == [
            USAGE_TITLE,
            HIT_RATE_TITLE,
            SOURCE_TITLE,
            TRANSFER_TITLE,
            HANDOFF_TITLE,
        ]
        assert "pulls a request's KV cache" in reporter.note.call_args_list[3].args[0]

    def test_a_disaggregated_run_names_each_workers_role(self, tmp_path):
        reporter = MagicMock()
        stats = worker_kv_stats(_export(tmp_path, DISAGG))
        report_kv_cache(reporter, stats, {"node:8100": "prefill", "node:8200": "decode"})
        usage, _, _, transfers, _ = reporter.table.call_args_list
        assert usage.args[0][:2] == ["role", "worker"] and transfers.args[0][:2] == ["role", "worker"]
        assert [row[:2] for row in usage.args[1]] == [["prefill", "node:8100"], ["decode", "node:8200"]]
        assert transfers.args[1] == [["decode", "node:8200", "30", "90.0", "4.5", "20.0", "1"]]

    def test_the_total_row_leaves_the_role_blank(self):
        stats = [WorkerKvStats(f"node:820{i}", transfers=1, bytes_transferred=1e9, transfer_seconds=1) for i in (0, 1)]
        roles = {"node:8200": "decode", "node:8201": "decode"}
        assert kv_transfer_rows(stats, roles)[-1][:2] == ["", "all workers"]

    def test_an_aggregated_server_gets_no_role_column(self, tmp_path):
        reporter = MagicMock()
        usage = {"vllm:kv_cache_usage_perc": DISAGG["vllm:kv_cache_usage_perc"]}
        report_kv_cache(reporter, worker_kv_stats(_export(tmp_path, usage)), {"node:8100": "server"})
        assert reporter.table.call_args.args[0][0] == "worker"

    def test_nothing_without_stats(self):
        reporter = MagicMock()
        report_kv_cache(reporter, [])
        reporter.table.assert_not_called()


MASTER = "http://node:9003/metrics"


def _labelled(url: str, label: str, value: str, **stats) -> dict:
    return {**_series(url, **stats), "labels": {label: value}}


STORE = {
    **DISAGG,
    "vllm:prompt_tokens_by_source": {
        "series": [
            _labelled(PREFILL, "source", "local_cache_hit", total=200.0),
            _labelled(PREFILL, "source", "external_kv_transfer", total=300.0),
            _labelled(PREFILL, "source", "local_compute", total=500.0),
            _labelled(DECODE, "source", "external_kv_transfer", total=1000.0),
        ]
    },
    "vllm:mooncake_store_operation_bytes": {
        "series": [
            _labelled(PREFILL, "operation", "load_get", total=4e9),
            _labelled(PREFILL, "operation", "save_put", total=6e9),
        ]
    },
    "vllm:mooncake_store_operation_time_seconds": {
        "series": [
            _labelled(PREFILL, "operation", "load_get", count=2, sum=2.0),
            _labelled(PREFILL, "operation", "save_put", count=2, sum=12.0),
        ]
    },
    "vllm:mooncake_store_operation": {
        "series": [
            {**_series(PREFILL, total=0.0), "labels": {"operation": "load_get", "status": status}}
            for status in ("ok", "partial_failure")
        ]
    },
    "master_total_capacity_bytes": {"series": [_series(MASTER, avg=1e11, max=1e11)]},
    "master_allocated_bytes": {"series": [_series(MASTER, avg=2e10, max=8e10)]},
    "master_key_count": {"series": [_series(MASTER, avg=200.0, max=800.0)]},
    "master_evicted_key_count": {"series": [_series(MASTER, total=40.0)]},
    "total_get_nums_": {"series": [_series(MASTER, total=100.0)]},
    "valid_get_nums_": {"series": [_series(MASTER, total=99.0)]},
    "master_batch_put_start_items": {"series": [_series(MASTER, total=900.0)]},
    "master_batch_put_end_items": {"series": [_series(MASTER, total=890.0)]},
    "master_batch_put_start_object_already_exists": {"series": [_series(MASTER, total=7.0)]},
}


class TestMooncakeStore:
    def test_no_master_scraped_is_no_store(self, tmp_path):
        assert mooncake_store_stats(tmp_path) is None
        assert mooncake_store_stats(_export(tmp_path, DISAGG)) is None

    def test_reads_the_masters_metrics(self, tmp_path):
        store = mooncake_store_stats(_export(tmp_path, STORE))
        assert (store.capacity_bytes, store.allocated_max_bytes, store.keys_max, store.evicted_keys) == (
            1e11,
            8e10,
            800.0,
            40.0,
        )
        assert (store.get_hit_rate, store.puts_skipped, store.puts_unfinished) == (0.99, 7.0, 3.0)

    def test_rows(self, tmp_path):
        _export(tmp_path, STORE)
        rows = {
            name: value
            for name, value, _ in mooncake_store_rows(mooncake_store_stats(tmp_path), worker_kv_stats(tmp_path))
        }
        assert (rows["used, mean"], rows["used, max"], rows["get hit rate (master)"]) == ("20.0", "80.0", "99.0")
        assert (rows["writes skipped, already in the store"], rows["writes not finished"]) == ("7", "3")
        assert rows["keys evicted"] == "40"
        assert (rows["loaded by workers, rate"], rows["saved by workers, rate"]) == ("2.00", "0.50")
        assert rows["loaded by workers, failed"] == "at least 1" and "saved by workers, failed" not in rows

    def test_transfers_read_around_the_run_replace_aiperfs(self, tmp_path):
        _export(tmp_path, STORE)
        reporter = MagicMock()
        moved = [StoreTransfers(5e9, 2, 0, 8e9, 4, 3), StoreTransfers(1e9, 1, 0)]
        report_kv_cache(
            reporter, worker_kv_stats(tmp_path), None, mooncake_store_stats(tmp_path), store_transfers=moved
        )
        rows = {name: value for name, value, _ in reporter.table.call_args.args[1]}
        assert (rows["loaded by workers"], rows["loaded by workers, rate"]) == ("6.0", "2.00")
        assert (rows["saved by workers"], rows["saved by workers, rate"]) == ("8.0", "2.00")
        assert (rows["loaded by workers, failed"], rows["saved by workers, failed"]) == ("0", "3")
        assert "leave out" not in reporter.note.call_args.args[0]

    def test_a_master_that_does_not_count_skipped_writes(self):
        store = MooncakeStoreStats(puts_started=900, puts_ended=890)
        rows = {name: value for name, value, _ in mooncake_store_rows(store)}
        assert (rows["writes skipped, already in the store"], rows["writes not finished"]) == ("-", "10")

    def test_a_metric_the_master_lacks_is_a_dash(self):
        rows = {name: value for name, value, _ in mooncake_store_rows(MooncakeStoreStats(capacity_bytes=1e9))}
        assert rows["capacity"] == "1.0" and {rows["gets"], rows["used, max"], rows["writes not finished"]} == {"-"}

    def test_the_report_adds_the_store_and_the_handoff(self, tmp_path):
        reporter = MagicMock()
        _export(tmp_path, STORE)
        report_kv_cache(reporter, worker_kv_stats(tmp_path), None, mooncake_store_stats(tmp_path))
        assert [call.kwargs["title"] for call in reporter.table.call_args_list] == [
            USAGE_TITLE,
            HIT_RATE_TITLE,
            SOURCE_TITLE,
            TRANSFER_TITLE,
            HANDOFF_TITLE,
            STORE_TITLE,
        ]


class TestStoreServer:
    @pytest.mark.parametrize(
        "text, capacity",
        [
            ("# HELP x\nmaster_total_capacity_bytes 1.073741824e+11\nother 1\n", 107374182400),
            ("up 1", None),  # another service on the port is no master
        ],
    )
    def test_the_masters_capacity_is_read_from_its_metrics(self, text, capacity):
        reply = MagicMock(ok=True, text=text)
        with patch("production_test_framework.vllm.mooncake_store.requests.get", return_value=reply):
            assert master_capacity("http://storehost:9103/metrics") == capacity

    def test_a_client_over_tcp_names_no_device(self):
        command = MooncakeStore("8GB", host="storehost", address="10.77.7.100").client_command()
        assert "--device_names=" in command and "--protocol=tcp" in command and "--port=50052" in command

    def test_the_masters_metrics_are_on_the_store_server(self):
        assert (
            MooncakeStore(host="me@storehost", metrics_port=9103).metrics_url("host1")
            == "http://storehost:9103/metrics"
        )
        assert MooncakeStore().metrics_url("host1") == "http://host1:9003/metrics"


class TestRoles:
    def test_the_worker_that_generates_is_decode_unless_named(self, tmp_path):
        stats = worker_kv_stats(_export(tmp_path, DISAGG))
        assert worker_roles(stats) == {"node:8100": "prefill", "node:8200": "decode"}
        assert worker_roles(stats, {"node:8100": "decode"})["node:8100"] == "decode"
        assert worker_roles([WorkerKvStats("node:8080")], {"node:8080": "server"}) == {}
        assert worker_roles([replace(w, decoded_tokens=0) for w in stats]) == worker_roles(stats)

    def test_a_push_counted_on_prefill_gives_the_same_roles_and_handoff(self, tmp_path):
        prefill, decode = worker_kv_stats(_export(tmp_path, STORE))
        decode = replace(decode, requests=15, queue_seconds=3.0)
        made = {name: getattr(decode, name) for name in NIXL_FIELDS}
        pushed = [replace(prefill, **made), replace(decode, **dict.fromkeys(NIXL_FIELDS, 0))]
        roles = worker_roles(pushed)
        assert roles == worker_roles([prefill, decode]) == {"node:8100": "prefill", "node:8200": "decode"}
        assert handoff_rows(pushed, roles, 2) == handoff_rows([prefill, decode], roles, 2) != []

    def test_the_handoff_leaves_out_what_prefill_moves_beside_decodes_pulls(self):
        stats = [WorkerKvStats("p:1", transfers=100), WorkerKvStats("d:1", transfers=10, requests=10)]
        assert handoff_rows(stats, {"p:1": "prefill", "d:1": "decode"})[0][1] == "10"

    def test_the_handoff_is_not_a_store_hit(self, tmp_path):
        stats = worker_kv_stats(_export(tmp_path, STORE))
        roles = worker_roles(stats)
        assert hit_rate_rows(stats, roles, True) == [
            ["prefill", "1,000", "20.0", "37.5", "-", "50.0"],
            ["decode", "1,000", "0.0", "-", "100.0", "0.0"],
        ]
        assert hit_rate_rows(stats, roles, False)[0][3] == "no store"

    @pytest.mark.parametrize(
        "store, cpu_offload, column, prefill_hit",
        [
            (MooncakeStoreStats(capacity_bytes=1e7), False, "store hit rate %", "37.5"),
            (None, True, "CPU offload hit rate %", "37.5"),
            (None, False, "store hit rate %", "no store"),
        ],
    )
    def test_the_hit_rate_names_the_tier_beyond_the_gpu(self, tmp_path, store, cpu_offload, column, prefill_hit):
        reporter = MagicMock()
        stats = worker_kv_stats(_export(tmp_path, STORE))
        report_kv_cache(reporter, stats, worker_roles(stats), store, cpu_offload=cpu_offload)
        (table,) = [c for c in reporter.table.call_args_list if c.kwargs["title"] == HIT_RATE_TITLE]
        assert (table.args[0][3], table.args[1][0][3]) == (column, prefill_hit)

    @pytest.mark.parametrize(
        "store, cpu_offload, store_row, cpu_row",
        [
            (True, False, ["Mooncake store", "300", "30.0", "-", "-"], ["CPU offload", "-", "-", "-", "-"]),
            (False, True, ["Mooncake store", "-", "-", "-", "-"], ["CPU offload", "300", "30.0", "-", "-"]),
        ],
        ids=["store", "CPU offload"],
    )
    def test_prompt_tokens_by_source_name_the_runs_tier(self, tmp_path, store, cpu_offload, store_row, cpu_row):
        stats = worker_kv_stats(_export(tmp_path, STORE))
        tier = "Mooncake store" if store else "CPU offload" if cpu_offload else None
        header, rows = kv_source_rows(stats, worker_roles(stats), tier)
        assert header == ["source", "prefill tokens", "prefill %", "decode tokens", "decode %"]
        assert rows == [
            ["GPU prefix cache", "200", "20.0", "0", "0.0"],
            store_row,
            cpu_row,
            ["transferred from prefill", "-", "-", "1,000", "100.0"],
            ["computed", "500", "50.0", "0", "0.0"],
            ["prompt tokens", "1,000", "100.0", "1,000", "100.0"],
        ]

    def test_prompt_tokens_by_source_keep_what_a_role_without_a_tier_loaded(self, tmp_path):
        stats = worker_kv_stats(_export(tmp_path, STORE))
        rows = {row[0]: row[1:] for row in kv_source_rows(stats, {w.endpoint: "server" for w in stats})[1]}
        assert rows["other KV connector"] == ["1,300", "65.0"]
        assert {rows[name][0] for name in ("Mooncake store", "CPU offload", "transferred from prefill")} == {"-"}
        assert kv_source_rows(stats, {}) == (["source"], [])

    def test_the_report_adds_prompt_tokens_by_source_with_a_column_pair_per_role(self, tmp_path):
        reporter = MagicMock()
        stats = worker_kv_stats(_export(tmp_path, STORE))
        report_kv_cache(reporter, [stats[0]], None, MooncakeStoreStats(capacity_bytes=1e7))
        (table,) = [c for c in reporter.table.call_args_list if c.kwargs["title"] == SOURCE_TITLE]
        assert table.args[0] == ["source", "server tokens", "server %"]
        assert table.args[1][1] == ["Mooncake store", "300", "30.0"]

    @pytest.mark.parametrize(
        "queued, time, rate",
        [
            (0.992, "862.0 to 992.0 ms", "1.59 to 1.83 GB/s"),
            (60, "862.0 to 3,448.0 ms", "0.46 to 1.83 GB/s"),
            (0, "862.0 to 3,448.0 ms", "0.46 to 1.83 GB/s"),
        ],
        ids=["queue time", "backed up", "no queue time"],
    )
    def test_handoff_rows_split_a_worker_across_its_gpus(self, queued, time, rate):
        stats = [
            WorkerKvStats(
                "node:8200",
                transfers=2144,
                bytes_transferred=843.3e9,
                transfer_seconds=2144 * 0.862,
                transferred_tokens=5_701_441,
                cached_tokens=274_910,
                requests=536,
                queue_seconds=536 * queued,
            )
        ]
        assert handoff_rows(stats, {"node:8200": "decode"}, gpus_per_worker=4) == [
            ["successful transfers", "2,144", "536", "4"],
            ["failed transfers", "0", "0", "0"],
            ["prompt tokens handed off", "5,701,441", "5,701,441", "10,637"],
            ["decode's prompt tokens received from prefill", "95.4%", "95.4%", "95.4%"],
            ["data moved", "843.3 GB", "210.8 GB, 0.39 GB per transfer", "1.57 GB"],
            ["time", "-", "862.0 ms per transfer", time],
            ["rate", "-", "0.46 GB/s per transfer", rate],
        ]

    def test_handoff_rows_with_one_transfer_a_request_are_exact(self):
        stats = [
            WorkerKvStats(
                f"node:820{i}",
                transfers=10,
                bytes_transferred=2e10,
                transfer_seconds=1,
                transferred_tokens=1000,
                requests=10,
            )
            for i in (0, 1)
        ]
        rows = {
            row[0]: row[1:] for row in handoff_rows(stats, {w.endpoint: "decode" for w in stats}, gpus_per_worker=1)
        }
        assert rows["prompt tokens handed off"] == ["2,000", "1,000", "100"]
        assert (rows["time"][2], rows["rate"][2]) == ("100.0 ms", "20.00 GB/s")

    def test_handoff_rows_without_the_gpus_or_requests(self, tmp_path):
        stats = worker_kv_stats(_export(tmp_path, STORE))
        rows = {row[0]: row[1:] for row in handoff_rows(stats, worker_roles(stats))}
        assert rows["successful transfers"] == ["30", "-", "-"]
        assert rows["data moved"] == ["90.0 GB", "3.00 GB per transfer", "-"]
        assert rows["time"] == ["-", "150.0 ms per transfer", "-"]
        assert handoff_rows(stats, {}) == []

    def test_requests_are_summed_over_finish_reasons_and_time_queued(self, tmp_path):
        finished = {"series": [_series(DECODE, total=3.0), _series(DECODE, total=2.0)]}
        queued = {"vllm:request_queue_time_seconds": {"series": [_series(DECODE, count=5, sum=1.5)]}}
        _, decode = worker_kv_stats(_export(tmp_path, {**DISAGG, "vllm:request_success": finished, **queued}))
        assert (decode.requests, decode.queue_seconds) == (5, 1.5)


class TestPrefixHits:
    @staticmethod
    def _expected(**sizes) -> ExpectedHitRate:
        TestPrefixHits.sizes = sizes
        return ExpectedHitRate(1000, 500, 0) if sizes["prefill_workers"] == 1 else ExpectedHitRate(1000, 100, 50)

    def _workers(self, **fields) -> list[WorkerKvStats]:
        return [
            WorkerKvStats(
                f"node:810{i}",
                cached_tokens=90,
                transferred_tokens=20,
                computed_tokens=890,
                cache_tokens=2048,
                **fields,
            )
            for i in (0, 1)
        ]

    def test_rows_with_a_store_sized_in_tokens_over_a_workers_gpus(self):
        rows = prefix_hit_rows(
            self._workers(store_token_bytes=500.0), self._expected, MooncakeStoreStats(capacity_bytes=1e7), 2
        )
        assert self.sizes == {"prefill_workers": 2, "gpu_cache_tokens": 2048, "store_cache_tokens": 1e4}
        assert rows == [
            ["expected, unlimited cache", "-", "-", "50.0"],
            ["expected, this setup (2 x 2,048 tokens on GPU, 10,000 in the store)", "10.0", "5.0", "15.0"],
            ["measured", "9.0", "2.0", "11.0"],
        ]

    def test_rows_without_a_store(self):
        rows = prefix_hit_rows(self._workers(), self._expected)
        assert rows[1] == ["expected, this setup (2 x 2,048 tokens on GPU)", "10.0", "-", "15.0"]
        assert self.sizes["store_cache_tokens"] == 0

    def test_rows_with_cpu_offload_model_the_gpu_alone(self):
        rows = prefix_hit_rows(self._workers(), self._expected, tier=True)
        assert rows[1:] == [
            ["expected, this setup (2 x 2,048 tokens on GPU)", "10.0", "-", "-"],
            ["measured", "9.0", "2.0", "11.0"],
        ]

    def test_no_row_for_a_setup_of_unknown_size(self):
        store = MooncakeStoreStats(capacity_bytes=1e7)
        for workers, gpus in ((self._workers(), 2), (self._workers(store_token_bytes=500.0), None)):
            rows = prefix_hit_rows(workers, self._expected, store, gpus)
            assert [row[0] for row in rows] == ["expected, unlimited cache", "measured"]
        assert len(prefix_hit_rows([WorkerKvStats("node:8100", computed_tokens=1)], self._expected)) == 2

    @pytest.mark.parametrize("caching, tokens", [("True", 6400), ("False", 0)])
    def test_reads_the_cache_and_a_tokens_bytes(self, tmp_path, caching, tokens):
        labels = {"engine": "0", "block_size": "64", "num_gpu_blocks": "100", "enable_prefix_caching": caching}
        metrics = {
            **STORE,
            "vllm:cache_config_info": {"series": [{**_series(PREFILL), "labels": labels}]},
            "vllm:mooncake_store_operation_keys": {"series": [_labelled(PREFILL, "operation", "save_put", total=1000)]},
        }
        prefill, decode = worker_kv_stats(_export(tmp_path, metrics))
        assert (prefill.cache_tokens, prefill.pool_tokens, prefill.store_token_bytes) == (tokens, 6400, 6e9 / 1000 / 64)
        assert (decode.cache_tokens, decode.pool_tokens, decode.store_token_bytes) == (None, None, None)

    def test_the_report_notes_a_trace_it_could_not_read(self, tmp_path):
        reporter = MagicMock()
        expected = MagicMock(side_effect=OSError("no trace"))
        report_kv_cache(reporter, worker_kv_stats(_export(tmp_path, DISAGG)), expected_hits=expected)
        assert PREFIX_HIT_TITLE not in [c.kwargs.get("title") for c in reporter.table.call_args_list]
        assert any("no trace" in c.args[0] for c in reporter.note.call_args_list)

    def test_the_report_sizes_by_the_gpus_of_a_worker_of_each_role(self):
        prefill = [
            WorkerKvStats(f"node:810{i}", computed_tokens=1, cache_tokens=2048, store_token_bytes=500.0) for i in (0, 1)
        ]
        decode = [
            WorkerKvStats(f"node:820{i}", transfers=10, bytes_transferred=8e9, transfer_seconds=1, decoded_tokens=5)
            for i in (0, 1)
        ]
        roles = {**{w.endpoint: "prefill" for w in prefill}, **{w.endpoint: "decode" for w in decode}}
        reporter = MagicMock()
        store = MooncakeStoreStats(capacity_bytes=1e7)
        report_kv_cache(
            reporter, prefill + decode, roles, store, {"prefill": 4, "decode": 4}, expected_hits=self._expected
        )
        assert self.sizes["store_cache_tokens"] == 1e7 / (500.0 * 4)
        (table,) = [c for c in reporter.table.call_args_list if c.kwargs["title"] == HANDOFF_TITLE]
        assert {row[0]: row[1:] for row in table.args[1]}["data moved"][1] == "2.0 GB, 0.80 GB per transfer"

    def test_the_report_leaves_out_decode(self, tmp_path):
        reporter = MagicMock()
        report_kv_cache(reporter, worker_kv_stats(_export(tmp_path, DISAGG)), expected_hits=self._expected)
        (table,) = [c for c in reporter.table.call_args_list if c.kwargs["title"] == PREFIX_HIT_TITLE]
        assert table.args[1][-1] == ["measured", "25.0", "-", "25.0"]


class TestRecordedMetrics:
    """report_server_kv_cache on metrics a recorder read, with the roles and GPUs the power sampler noted."""

    POWER = PowerSummary(
        worker_roles={"node:8100": "prefill", "node:8200": "decode"},
        worker_gpus={"node:8100": 2, "node:8200": 2},
        role_worker_gpus={"prefill": 2, "decode": 2},
    )

    @pytest.mark.parametrize(
        "metrics, cpu_offload, column, prefill_hit, store_table",
        [
            (STORE, False, "store hit rate %", "37.5", True),
            (
                {k: v for k, v in STORE.items() if not k.startswith(("master_", "total_get", "valid_get"))},
                True,
                "CPU offload hit rate %",
                "37.5",
                False,
            ),
            (DISAGG, False, "store hit rate %", "no store", False),
        ],
        ids=["store", "CPU offload", "no store"],
    )
    def test_each_arm_reports_its_hit_rate_by_role(self, metrics, cpu_offload, column, prefill_hit, store_table):
        reporter = MagicMock()
        workers = report_server_kv_cache(reporter, metrics, self.POWER, cpu_offload=cpu_offload)
        assert [w.endpoint for w in workers] == ["node:8100", "node:8200"]
        tables = {call.kwargs["title"]: call for call in reporter.table.call_args_list}
        expected = [USAGE_TITLE, HIT_RATE_TITLE, SOURCE_TITLE, TRANSFER_TITLE, HANDOFF_TITLE]
        assert expected == [t for t in tables if t != STORE_TITLE]
        assert (STORE_TITLE in tables) is store_table and PREFIX_HIT_TITLE not in tables
        hit = tables[HIT_RATE_TITLE]
        assert (hit.args[0][3], hit.args[1][0][:1], hit.args[1][0][3]) == (column, ["prefill"], prefill_hit)
        assert tables[HANDOFF_TITLE].args[1][0][2] == "15"  # 30 transfers over the power sampler's 2 decode GPUs

    def test_transfers_read_around_the_run_go_to_the_stores_table(self):
        reporter = MagicMock()
        moved = [StoreTransfers(store_loaded_bytes=8e9, store_load_seconds=4.0)]
        report_server_kv_cache(reporter, STORE, None, moved)
        (store,) = [c for c in reporter.table.call_args_list if c.kwargs["title"] == STORE_TITLE]
        assert ["loaded by workers", "8.0", "GB"] in store.args[1]

    def test_a_recorders_store_counts_are_exact(self):
        reporter = MagicMock()
        recorded = {
            name: {"series": [{**series, "exact": True} for series in metric["series"]]}
            for name, metric in STORE.items()
        }
        workers = report_server_kv_cache(reporter, recorded)
        assert [w.store_counts_exact for w in workers] == [True, None]  # decode used no store
        (store,) = [c for c in reporter.table.call_args_list if c.kwargs["title"] == STORE_TITLE]
        # Its failed-load series counted none in the run; aiperf's count of it is "at least 1"
        assert ["loaded by workers, failed", "0", "operations"] in store.args[1]
        assert not any(STORE_FIRST_CAPTION in call.args[0] for call in reporter.note.call_args_list)

    @pytest.mark.parametrize("source", ["export", "unmarked"])
    def test_aiperfs_store_counts_are_at_least(self, tmp_path, source):
        reporter = MagicMock()
        report_server_kv_cache(reporter, _export(tmp_path, STORE) if source == "export" else STORE)
        (store,) = [c for c in reporter.table.call_args_list if c.kwargs["title"] == STORE_TITLE]
        assert ["loaded by workers, failed", "at least 1", "operations"] in store.args[1]
        assert STORE_FIRST_CAPTION in reporter.note.call_args.args[0]
