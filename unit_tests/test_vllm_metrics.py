# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for reading vLLM workers' KV cache metrics and charting them over a run."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pytest
import requests

from production_test_framework.agentx.power import (
    GpuReading,
    GpuSample,
    PowerReadingUnavailable,
    PowerSampler,
    PowerSummary,
)
from production_test_framework.agentx.server_metrics import mooncake_store_stats, worker_kv_stats
from production_test_framework.reporting.power import (
    TRANSFER_RATE_CAPTION,
    _transfer_rate_lines,
    _usage_lines,
    gpu_activity_figure,
    kv_cache_figure,
    report_power,
)
from production_test_framework.vllm.metrics import (
    MetricsUnavailable,
    ServerMetricsRecorder,
    StoreTransfers,
    WorkerReading,
    metric_values,
    read_store_transfers,
    store_transfers_since,
    worker_reading,
)
from production_test_framework.vllm.server import VllmWorker

METRICS = """# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen3-8B"} 0.25
vllm:kv_cache_usage_perc{engine="1",model_name="Qwen/Qwen3-8B"} 0.75
vllm:nixl_bytes_transferred_count{engine="0",model_name="Qwen/Qwen3-8B"} 40.0
vllm:nixl_bytes_transferred_sum{engine="0",model_name="Qwen/Qwen3-8B"} 3.4903425024e+010
vllm:nixl_bytes_transferred_bucket{engine="0",le="+Inf",model_name="Qwen/Qwen3-8B"} 40.0
"""


def _response(text: str = METRICS, status: int = 200) -> MagicMock:
    response = MagicMock(text=text, status_code=status)
    response.raise_for_status.side_effect = None if status == 200 else requests.HTTPError(f"{status}")
    return response


class TestWorkerReading:
    def test_metric_values_keeps_every_label_set(self):
        values = metric_values(METRICS)
        assert values["vllm:kv_cache_usage_perc"] == [0.25, 0.75]
        assert values["vllm:nixl_bytes_transferred_sum"] == [3.4903425024e10]

    def test_reads_usage_averaged_across_engines_and_bytes_moved(self):
        with patch("production_test_framework.vllm.metrics.requests.get", return_value=_response()) as get:
            reading = worker_reading("http://node:8200/metrics")
        assert get.call_args.args[0] == "http://node:8200/metrics"
        assert reading == WorkerReading("node:8200", 50.0, 3.4903425024e10)

    def test_a_worker_without_nixl_reports_no_bytes(self):
        text = 'vllm:kv_cache_usage_perc{engine="0"} 0.1\n'
        with patch("production_test_framework.vllm.metrics.requests.get", return_value=_response(text)):
            reading = worker_reading("http://node:8080/metrics")
        assert (reading.kv_cache_usage_pct, reading.kv_bytes_transferred) == (pytest.approx(10.0), None)

    @pytest.mark.parametrize(
        "outcome", [requests.ConnectionError("refused"), _response(status=503)], ids=["unreachable", "error status"]
    )
    def test_an_unreadable_worker_raises(self, outcome):
        get = {"side_effect": outcome} if isinstance(outcome, Exception) else {"return_value": outcome}
        with patch("production_test_framework.vllm.metrics.requests.get", **get):
            with pytest.raises(MetricsUnavailable, match="node:8100"):
                worker_reading("http://node:8100/metrics")


class TestSamplerWorkers:
    def test_samples_the_workers_with_the_gpus(self):
        sampler = PowerSampler()
        with patch("production_test_framework.agentx.power.threading.Thread"):
            sampler.start(
                [VllmWorker("prefill", 8100, (0,), hostname="node"), VllmWorker("decode", 8200, (1,), hostname="node")]
            )
        with (
            patch("production_test_framework.agentx.power.gpu_readings", return_value=[]),
            patch(
                "production_test_framework.agentx.power.worker_reading",
                side_effect=[WorkerReading("node:8100", 10.0), MetricsUnavailable("node:8200: refused")],
            ),
        ):
            sampler._sample()
        summary = sampler.stop()
        assert [sample.workers for sample in summary.timeline] == [(WorkerReading("node:8100", 10.0),)]
        assert summary.errors == ["vLLM metrics: node:8200: refused"]
        assert summary.gpu_roles == {"GPU 0": "prefill", "GPU 1": "decode"}
        assert summary.worker_roles == {"node:8100": "prefill", "node:8200": "decode"}
        assert summary.worker_gpus == {"node:8100": 1, "node:8200": 1}
        assert summary.role_worker_gpus == {"prefill": 1, "decode": 1}

    def test_reads_the_metrics_urls_given(self):
        sampler = PowerSampler()
        with patch("production_test_framework.agentx.power.threading.Thread"):
            sampler.start(
                [VllmWorker("prefill", 8100, (0,), hostname="node"), VllmWorker("decode", 8200, (1,), hostname="node")],
                ["http://other:8000/metrics"],
            )
        with (
            patch("production_test_framework.agentx.power.gpu_readings", return_value=[]),
            patch(
                "production_test_framework.agentx.power.worker_reading", return_value=WorkerReading("other:8000")
            ) as read,
        ):
            sampler._sample()
        summary = sampler.stop()
        read.assert_called_once_with("http://other:8000/metrics")
        assert summary.gpu_roles == {"GPU 0": "prefill", "GPU 1": "decode"}
        assert summary.worker_roles == summary.worker_gpus == {}
        assert summary.role_worker_gpus == {"prefill": 1, "decode": 1}

    def test_no_urls_reads_no_worker(self):
        sampler = PowerSampler()
        with (
            patch("production_test_framework.agentx.power.gpu_readings", return_value=[]),
            patch("production_test_framework.agentx.power.worker_reading") as read,
        ):
            sampler._sample()
        read.assert_not_called()
        assert sampler.stop().timeline == []


def _timeline(*samples: tuple[float, list[WorkerReading]]) -> PowerSummary:
    return PowerSummary(timeline=[GpuSample(seconds, (), tuple(workers)) for seconds, workers in samples])


DISAGG = _timeline(
    (0.0, [WorkerReading("node:8100", 20.0, 0.0), WorkerReading("node:8200", 40.0, 0.0)]),
    (5.0, [WorkerReading("node:8100", 30.0, 0.0), WorkerReading("node:8200", 60.0, 1.0e10)]),
    (10.0, [WorkerReading("node:8100", 40.0, 0.0), WorkerReading("node:8200", 80.0, 3.0e10)]),
)


class TestSamplerHosts:
    TARGET, HOST2 = MagicMock(hostname="host1"), MagicMock(hostname="host2")
    HOSTS = {"host1": TARGET, "host2": HOST2}
    # Prefill on the target, which has no address; decode on host2
    WORKERS = [
        VllmWorker("prefill", 8100, (0,), hostname="localhost"),
        VllmWorker("decode", 8200, (0,), hostname="host2", address="10.0.0.2"),
    ]

    def _sample(self, server_watts):
        sampler = PowerSampler(server=True, host=self.TARGET, hosts=self.HOSTS)
        with patch("production_test_framework.agentx.power.threading.Thread"):
            sampler.start(self.WORKERS, [])
        gpus = {self.TARGET: [GpuReading(0, 100.0)], self.HOST2: [GpuReading(0, 50.0)]}
        with (
            patch("production_test_framework.agentx.power.gpu_readings", side_effect=lambda host, *_: gpus[host]),
            patch("production_test_framework.agentx.power.server_power_watts", side_effect=server_watts),
        ):
            sampler._sample()
        return sampler.stop()

    def test_every_host_the_workers_run_on_is_sampled_and_added_up(self):
        summary = self._sample({self.TARGET: 500.0, self.HOST2: 300.0}.__getitem__)
        assert [gpu.label for gpu in summary.timeline[0].gpus] == ["host1 GPU 0", "host2 GPU 0"]
        assert (summary.gpu_count, summary.gpu_avg_w, summary.server_avg_w) == (2, 75.0, 800.0)
        assert summary.gpu_roles == {"host1 GPU 0": "prefill", "host2 GPU 0": "decode"}

    def test_a_host_missed_in_a_later_sample_still_counts_its_gpus(self):
        sampler = PowerSampler(host=self.TARGET, hosts=self.HOSTS)
        with patch("production_test_framework.agentx.power.threading.Thread"):
            sampler.start(self.WORKERS, [])
        host2 = iter([[GpuReading(0, 50.0), GpuReading(1, 50.0)], []])
        with patch(
            "production_test_framework.agentx.power.gpu_readings",
            side_effect=lambda host, *_: [GpuReading(0, 100.0)] if host is self.TARGET else next(host2),
        ):
            sampler._sample()
            sampler._sample()
        assert sampler.stop().gpu_count == 3

    def test_server_power_is_a_total_only_where_every_host_was_read(self):
        def watts(host):
            if host is self.HOST2:
                raise PowerReadingUnavailable("ipmitool dcmi power reading", "no BMC")
            return 500.0

        summary = self._sample(watts)
        assert summary.server_avg_w is None
        assert summary.errors == ["host2: ipmitool dcmi power reading: no BMC"]


class TestKvCacheFigure:
    def test_charts_usage_and_transfer_rate_under_a_worker_legend(self):
        figure = kv_cache_figure(DISAGG)
        assert "KV cache usage" in figure and "KV transfer rate" in figure
        assert "each vLLM worker" in figure and "mean of the workers" in figure

    def test_usage_has_every_worker_then_their_mean(self):
        assert _usage_lines(DISAGG.timeline) == [
            ("node:8100", [(0.0, 20.0), (5.0, 30.0), (10.0, 40.0)]),
            ("node:8200", [(0.0, 40.0), (5.0, 60.0), (10.0, 80.0)]),
            ("mean of the workers", [(0.0, 30.0), (5.0, 45.0), (10.0, 60.0)]),
        ]

    def test_transfer_rate_is_gigabytes_a_second_between_samples_for_workers_that_moved(self):
        assert _transfer_rate_lines(DISAGG.timeline) == [
            ("node:8200", [(5.0, 2.0), (10.0, 4.0)]),
            ("mean of the workers", [(5.0, 2.0), (10.0, 4.0)]),
        ]

    def test_an_aggregated_run_has_no_transfer_panel(self):
        workers = [(s, [WorkerReading("node:8080", 10.0 * s, 0.0)]) for s in (0.0, 5.0, 10.0)]
        summary = _timeline(*workers)
        assert _transfer_rate_lines(summary.timeline) == []
        figure = kv_cache_figure(summary)
        assert "KV cache usage" in figure and "KV transfer rate" not in figure

    def test_a_restarted_worker_does_not_chart_a_negative_rate(self):
        summary = _timeline(
            (0.0, [WorkerReading("node:8200", 1.0, 5.0e9)]),
            (5.0, [WorkerReading("node:8200", 1.0, 1.0e9)]),
            (10.0, [WorkerReading("node:8200", 1.0, 2.0e9)]),
            (15.0, [WorkerReading("node:8200", 1.0, 3.0e9)]),
        )
        assert _transfer_rate_lines(summary.timeline)[0] == ("node:8200", [(10.0, 0.2), (15.0, 0.2)])

    def test_no_worker_samples_draw_nothing(self):
        assert kv_cache_figure(PowerSummary()) == ""

    def test_report_power_adds_the_figure_and_the_transfer_caption(self):
        reporter = MagicMock()
        report_power(reporter, DISAGG)
        assert "vLLM KV cache" in [call.kwargs["title"] for call in reporter.figure.call_args_list]
        assert TRANSFER_RATE_CAPTION in [call.args[0] for call in reporter.note.call_args_list]


def _disagg(*samples: tuple[float, list[GpuReading]]) -> PowerSummary:
    return PowerSummary(
        timeline=[GpuSample(seconds, tuple(gpus)) for seconds, gpus in samples],
        gpu_roles={"GPU 0": "prefill", "GPU 1": "prefill", "GPU 2": "decode"},
        gpu_limit_w=300.0,
    )


class TestRoleSplit:
    def test_disaggregated_gpu_activity_draws_each_role_and_its_mean(self):
        summary = _disagg(
            (
                0.0,
                [
                    GpuReading(0, 100.0, busy_pct=20.0),
                    GpuReading(1, 100.0, busy_pct=40.0),
                    GpuReading(2, 1.0, busy_pct=90.0),
                ],
            ),
            (
                5.0,
                [
                    GpuReading(0, 100.0, busy_pct=60.0),
                    GpuReading(1, 100.0, busy_pct=80.0),
                    GpuReading(2, 1.0, busy_pct=70.0),
                ],
            ),
        )
        figure = gpu_activity_figure(summary)
        assert "each prefill GPU" in figure and "decode mean" in figure and "mean of the GPUs" not in figure
        assert "<title>GPU 2 (decode)</title>" in figure
        # Busy and power have values; memory busy has none, so it is left out.
        assert figure.count("class='cp4'") == figure.count("class='cd4'") == 2 + 1

    def test_role_means_average_only_that_roles_gpus(self):
        from production_test_framework.reporting.power import _by_role

        lines = _by_role(
            [(0.0, [("GPU 0", 20.0), ("GPU 1", 40.0), ("GPU 2", 90.0), ("GPU 3", 5.0)])],
            {"GPU 0": "prefill", "GPU 1": "prefill", "GPU 2": "decode"},
        )
        assert [(label, css) for label, _, css in lines] == [
            ("GPU 0 (prefill)", "cp1"),
            ("GPU 1 (prefill)", "cp1"),
            ("GPU 2 (decode)", "cd1"),
            ("prefill mean", "cp4"),
            ("decode mean", "cd4"),
        ]
        assert lines[3][1] == [(0.0, 30.0)]

    def test_aggregated_gpu_activity_keeps_one_mean(self):
        summary = _disagg((0.0, [GpuReading(0, 100.0, busy_pct=20.0)]), (5.0, [GpuReading(0, 100.0, busy_pct=60.0)]))
        summary.gpu_roles = {"GPU 0": "server"}
        figure = gpu_activity_figure(summary)
        assert "mean of the GPUs" in figure and "prefill" not in figure

    def test_disaggregated_kv_cache_labels_workers_by_role(self):
        summary = PowerSummary(timeline=DISAGG.timeline, worker_roles={"node:8100": "prefill", "node:8200": "decode"})
        figure = kv_cache_figure(summary)
        assert "<title>node:8100 (prefill)</title>" in figure and "each decode worker" in figure


class TestSamplerTiming:
    def test_readings_are_taken_at_once(self):
        sampler = PowerSampler(server=True)
        with patch("production_test_framework.agentx.power.threading.Thread"):
            sampler.start(
                [VllmWorker("prefill", 8100, (0,), hostname="node"), VllmWorker("decode", 8200, (1,), hostname="node")]
            )
        started = threading.Barrier(4, timeout=5)

        def slow(value):
            def read(*args, **kwargs):
                started.wait()
                return value

            return read

        with (
            patch("production_test_framework.agentx.power.gpu_readings", side_effect=slow([GpuReading(0, 10.0)])),
            patch("production_test_framework.agentx.power.server_power_watts", side_effect=slow(200.0)),
            patch(
                "production_test_framework.agentx.power.worker_reading", side_effect=slow(WorkerReading("node:8100"))
            ),
        ):
            # Each reading waits for the other three, so only reading them at once finishes.
            sampler._sample()
        summary = sampler.stop()
        assert (len(summary.timeline[0].workers), summary.server_avg_w) == (2, 200.0)

    def test_samples_keep_to_the_interval_after_a_slow_one(self):
        sampler = PowerSampler(interval=5.0)
        clock = iter([0.0, 1.0, 12.0, 16.0])
        waits = []

        def wait(seconds):
            waits.append(seconds)
            if len(waits) == 3:
                sampler._stop.set()

        with (
            patch("production_test_framework.agentx.power.time.monotonic", side_effect=lambda: next(clock)),
            patch.object(sampler, "_sample"),
            patch.object(sampler._stop, "wait", side_effect=wait),
        ):
            sampler._run()
        # Due at 5 (sampled by 1), then 15 after overrunning 10 (sampled by 12), then 20.
        assert waits == [4.0, 3.0, 4.0]


def _store_text(*samples: tuple[str, str, float, float, int]) -> str:
    lines = []
    for operation, status, moved, seconds, count in samples:
        labels = f'{{engine="0",model_name="Qwen/Qwen3-8B",operation="{operation}",status="{status}"}}'
        lines += [
            f"vllm:mooncake_store_operation_bytes_total{labels} {moved}",
            f"vllm:mooncake_store_operation_bytes_created{labels} 1.79e+09",
            f"vllm:mooncake_store_operation_time_seconds_sum{labels} {seconds}",
            f"vllm:mooncake_store_operation_time_seconds_count{labels} {count}",
            f"vllm:mooncake_store_operation_total{labels} {count}",
        ]
    return "\n".join(lines)


class TestStoreTransfers:
    URL = "http://node:8100/metrics"

    def _since(self, before, after) -> list[StoreTransfers] | None:
        with patch("production_test_framework.vllm.metrics.requests.get", side_effect=[before, after]):
            return store_transfers_since(read_store_transfers([self.URL]))

    def test_a_counter_missing_before_the_run_starts_at_zero(self):
        after = _store_text(("load_get", "ok", 4e9, 2, 3), ("save_put", "ok", 6e9, 3, 5))
        assert self._since(_response(METRICS), _response(after)) == [StoreTransfers(4e9, 2, 0, 6e9, 3, 0)]

    def test_leaves_out_what_came_before_the_run(self):
        before = _store_text(("load_get", "ok", 1e9, 1, 1), ("load_get", "partial_failure", 1e9, 1, 4))
        after = _store_text(
            ("load_get", "ok", 3e9, 2, 2), ("load_get", "partial_failure", 1e9, 1, 4), ("save_put", "error", 5e9, 1, 2)
        )
        assert self._since(_response(before), _response(after)) == [StoreTransfers(2e9, 1, 0, 5e9, 1, 2)]

    def test_an_unreadable_or_restarted_worker_is_unknown(self):
        text = _store_text(("load_get", "ok", 4e9, 2, 3))
        assert self._since(_response(text), _response(METRICS)) is None
        assert self._since(_response(text), _response(status=503)) is None
        assert self._since(_response(status=503), _response(text)) is None


def _worker_text(usage: float, cached: float, preempted: float, transfers: float, store: str = "") -> str:
    return f"""# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{{engine="0",model_name="m"}} {usage}
# TYPE vllm:prompt_tokens_by_source counter
vllm:prompt_tokens_by_source_total{{engine="0",source="local_cache_hit"}} {cached}
vllm:prompt_tokens_by_source_created{{engine="0",source="local_cache_hit"}} 1.7e9
vllm:prompt_tokens_by_source_total{{engine="0",source="local_compute"}} 100.0
# TYPE vllm:num_preemptions counter
vllm:num_preemptions_total{{engine="0"}} {preempted}
# TYPE vllm:nixl_xfer_time_seconds histogram
vllm:nixl_xfer_time_seconds_bucket{{engine="0",le="0.1"}} {transfers}
vllm:nixl_xfer_time_seconds_bucket{{engine="0",le="+Inf"}} {transfers}
vllm:nixl_xfer_time_seconds_count{{engine="0"}} {transfers}
vllm:nixl_xfer_time_seconds_sum{{engine="0"}} {transfers / 20}
{store}"""


MASTER_TEXT = """# TYPE master_total_capacity_bytes gauge
master_total_capacity_bytes 1e11
# TYPE master_allocated_bytes gauge
master_allocated_bytes {allocated}
# TYPE master_batch_put_start_items_total counter
master_batch_put_start_items_total {puts}
# TYPE total_get_nums_ counter
total_get_nums_ {gets}
"""


class TestServerMetricsRecorder:
    WORKER = "http://node:8100/metrics"
    MASTER = "http://store:9003/metrics"

    def _record(self, texts: dict[str, list[str]], *actions: str) -> dict:
        """What the recorder gives for *texts*, each server's answers in turn ("" for none), after *actions*."""

        def get(url, timeout):
            text = texts[url].pop(0)
            return _response(text) if text else _response("", 503)

        recorder = ServerMetricsRecorder([self.WORKER, self.MASTER], interval=3600)
        with patch("production_test_framework.vllm.metrics.requests.Session.get", side_effect=get):
            recorder.start()
            for action in actions:
                getattr(recorder, action)()
            return recorder.stop()

    def test_sums_up_a_run_as_aiperfs_export_does(self):
        loaded = 'vllm:mooncake_store_operation_bytes_total{engine="0",operation="load_get"} 4e9\n'
        store = f"# TYPE vllm:mooncake_store_operation_bytes counter\n{loaded}"
        metrics = self._record(
            {
                self.WORKER: [
                    _worker_text(0.1, 50, 2, 10),
                    _worker_text(0.5, 80, 2, 30),
                    _worker_text(0.9, 250, 5, 40, store),
                ],
                self.MASTER: [
                    MASTER_TEXT.format(allocated=1e10, puts=100, gets=7),
                    MASTER_TEXT.format(allocated=3e10, puts=600, gets=57),
                    MASTER_TEXT.format(allocated=2e10, puts=1000, gets=107),
                ],
            },
            "read",
        )
        (usage,) = metrics["vllm:kv_cache_usage_perc"]["series"]
        assert usage["endpoint_url"] == self.WORKER and usage["labels"] == {"engine": "0", "model_name": "m"}
        assert usage["stats"] == {"avg": pytest.approx(0.5), "p90": pytest.approx(0.82), "max": 0.9}
        sources = {
            s["labels"]["source"]: s["stats"]["total"] for s in metrics["vllm:prompt_tokens_by_source"]["series"]
        }
        assert sources == {"local_cache_hit": 200.0, "local_compute": 0.0}
        (transfers,) = metrics["vllm:nixl_xfer_time_seconds"]["series"]
        assert transfers["stats"] == {"count": 30.0, "sum": 1.5} and transfers["buckets"] == {"0.1": 30.0, "+Inf": 30.0}
        # A series a worker adds during the run counts from 0
        assert metrics["vllm:mooncake_store_operation_bytes"]["series"][0]["stats"] == {"total": 4e9}

        (worker,) = worker_kv_stats(metrics)
        assert worker.store_counts_exact
        assert (worker.endpoint, worker.cached_tokens, worker.preemptions, worker.store_loaded_bytes) == (
            "node:8100",
            200.0,
            3,
            4e9,
        )
        assert (worker.usage_avg_pct, worker.usage_max_pct) == (pytest.approx(50.0), 90.0)
        store_stats = mooncake_store_stats(metrics)
        assert (store_stats.capacity_bytes, store_stats.allocated_avg_bytes, store_stats.allocated_max_bytes) == (
            1e11,
            2e10,
            3e10,
        )
        assert (store_stats.puts_started, store_stats.gets) == (900.0, 100.0)

    def test_a_server_that_never_answers_has_no_series(self):
        metrics = self._record({self.WORKER: [_worker_text(0.1, 0, 0, 0)] * 2, self.MASTER: ["", ""]})
        assert "master_total_capacity_bytes" not in metrics and mooncake_store_stats(metrics) is None
        assert [w.endpoint for w in worker_kv_stats(metrics)] == ["node:8100"]

    def test_a_counter_that_restarts_counts_from_0(self):
        metrics = self._record(
            {self.WORKER: [_worker_text(0.1, 500, 9, 0), _worker_text(0.1, 30, 1, 0)], self.MASTER: ["", ""]}
        )
        assert worker_kv_stats(metrics)[0].preemptions == 1

    def test_stopping_a_recorder_never_started_gives_nothing(self):
        assert ServerMetricsRecorder([self.WORKER]).stop() == {}

    def test_a_restart_restarts_the_whole_series_at_once(self):
        # Between reads 2 and 3 the worker restarted: its sum fell, but its count is back above the last read's
        texts = [_worker_text(0.1, 0, 0, transfers) for transfers in (10, 20, 25, 30)]
        texts[2] = texts[2].replace('_sum{engine="0"} 1.25', '_sum{engine="0"} 0.5')
        metrics = self._record({self.WORKER: texts, self.MASTER: [""] * 4}, "read", "read")
        (transfers,) = metrics["vllm:nixl_xfer_time_seconds"]["series"]
        # 10 before the restart, all 25 at it, then 5 more; likewise the sum: 0.5, 0.5, then 1.0
        assert transfers["stats"] == {"count": 40.0, "sum": 0.5 + 0.5 + 1.0}
        assert transfers["buckets"] == {"0.1": 40.0, "+Inf": 40.0}

    def test_a_server_that_misses_the_start_counts_from_its_first_answer(self, caplog):
        store = "# TYPE vllm:mooncake_store_operation_bytes counter\n" + (
            'vllm:mooncake_store_operation_bytes_total{{engine="0",operation="load_get"}} {}\n'
        )
        late = [_worker_text(0.1, 30, 2, 0, store.format(1e9)), _worker_text(0.1, 50, 3, 0, store.format(4e9))]
        metrics = self._record({self.WORKER: ["", *late], self.MASTER: [""] * 3}, "read")
        (worker,) = worker_kv_stats(metrics)
        # What it counted before its first answer is left out, so its store counts are not exact
        assert (worker.cached_tokens, worker.preemptions, worker.store_loaded_bytes) == (20.0, 1, 3e9)
        assert worker.store_counts_exact is False
        assert "did not answer at the start" in caplog.text

    def test_gauges_read_before_begin_gauges_are_left_out(self):
        usages = (0.0, 0.0, 0.6, 0.8)
        texts = [_worker_text(usage, 0, 0, 0) for usage in usages]
        metrics = self._record({self.WORKER: texts, self.MASTER: [""] * 4}, "read", "begin_gauges", "read")
        (usage,) = metrics["vllm:kv_cache_usage_perc"]["series"]
        assert usage["stats"]["avg"] == pytest.approx(0.7) and usage["stats"]["max"] == 0.8

    def test_each_server_is_read_on_its_own_session_at_each_intervals_mark(self):
        sessions = {}

        def get(session, url, timeout):
            sessions.setdefault(url, set()).add(id(session))
            return _response(_worker_text(0.1, 0, 0, 0))

        recorder = ServerMetricsRecorder([self.WORKER, self.MASTER], interval=0.01)
        with patch("production_test_framework.vllm.metrics.requests.Session.get", autospec=True, side_effect=get):
            recorder.start()
            threading.Event().wait(0.1)
            metrics = recorder.stop()
        assert [len(ids) for ids in sessions.values()] == [1, 1] and len(set().union(*sessions.values())) == 2
        (usage, _) = metrics["vllm:kv_cache_usage_perc"]["series"]
        assert usage["stats"]["max"] == 0.1

    def test_a_second_start_or_a_failed_one_leaves_no_threads_or_sessions(self):
        recorder = ServerMetricsRecorder([self.WORKER], interval=3600)
        with patch("production_test_framework.vllm.metrics.requests.Session.get", return_value=_response()):
            recorder.start()
            first = recorder._pool
            recorder.start()
            assert first._shutdown and recorder._pool is not first
            recorder.stop()
        assert (recorder._pool, recorder._thread, recorder._sessions) == (None, None, {})
        with (
            patch("production_test_framework.vllm.metrics.requests.Session.get", side_effect=KeyboardInterrupt),
            pytest.raises(KeyboardInterrupt),
        ):
            recorder.start()
        assert (recorder._pool, recorder._thread, recorder._sessions) == (None, None, {})
        assert recorder.stop() == {}

    def test_closing_reads_no_more(self):
        recorder = ServerMetricsRecorder([self.WORKER], interval=3600)
        with patch("production_test_framework.vllm.metrics.requests.Session.get", return_value=_response()) as get:
            recorder.start()
            recorder.close()
            assert get.call_count == 1 and recorder.stop() == {}

    def test_a_read_left_over_from_an_earlier_run_keeps_nothing(self):
        recorder = ServerMetricsRecorder([self.WORKER], interval=3600)
        text = _response(_worker_text(0.1, 0, 0, 0))
        with patch("production_test_framework.vllm.metrics.requests.Session.get", return_value=text) as get:
            recorder.start()
            stale = recorder._pool
            recorder.start()
            with ThreadPoolExecutor(1) as other:
                recorder._read_with(other)
            # Read, but not kept: each gauge has the new run's one read
            assert get.call_count == 3 and {len(reads) for reads in recorder._gauges.values()} == {1}
            # A thread of the earlier run ends at its next mark: its pool is shut down
            recorder._run(time.monotonic() - 3600, stale, threading.Event())
            recorder.close()
