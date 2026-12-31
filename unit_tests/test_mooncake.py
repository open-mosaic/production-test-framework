# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the Mooncake FAST'25 traces: their download and the windows replayed from them."""

import hashlib
import json
import math
from unittest.mock import MagicMock, patch

import pytest
import requests

from production_test_framework.workload import mooncake_workload, session_trace

REQUESTS = [
    {"timestamp": 0, "input_length": 6000, "output_length": 10, "hash_ids": [0]},
    {"timestamp": 1000, "input_length": 9000, "output_length": 10, "hash_ids": [0, 1]},
    {"timestamp": 2000, "input_length": 100, "output_length": 10, "hash_ids": [2]},
    {"timestamp": 3000, "input_length": 100, "output_length": 10, "hash_ids": [3]},
]
DATA = "".join(json.dumps(request) + "\n" for request in REQUESTS).encode()


def _trace(tmp_path, monkeypatch, data=DATA):
    monkeypatch.setitem(mooncake_workload.MOONCAKE_TRACES, "conversation", hashlib.sha256(data).hexdigest())
    return mooncake_workload.MooncakeTrace(root=tmp_path / "home")


def _source(tmp_path, data=DATA):
    source = tmp_path / "conversation_trace.jsonl"
    source.write_bytes(data)
    return source


class TestMooncakeTrace:
    def test_rejects_a_trace_mooncake_lacks(self):
        with pytest.raises(ValueError, match="conversation, toolagent, synthetic"):
            mooncake_workload.MooncakeTrace(name="arxiv")

    def test_copies_a_local_trace_once_and_records_it(self, tmp_path, monkeypatch):
        trace = _trace(tmp_path, monkeypatch)
        assert trace.install(_source(tmp_path)) is True
        assert trace.path.read_bytes() == DATA
        assert json.loads(trace.marker.read_text())["commit"] == mooncake_workload.MOONCAKE_COMMIT
        assert trace.install(_source(tmp_path)) is False
        assert sorted(path.name for path in trace.path.parent.iterdir()) == [
            "conversation_trace.jsonl",
            "installed.json",
        ]

    def test_downloads_the_trace_at_the_pinned_commit(self, tmp_path, monkeypatch):
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [DATA[:10], DATA[10:]]
        trace = _trace(tmp_path, monkeypatch)
        with patch.object(session_trace.requests, "get", return_value=response) as get:
            assert trace.install() is True
        assert get.call_args.args[0] == (
            "https://raw.githubusercontent.com/kvcache-ai/Mooncake/7472d4eafd1d9d10fd0c73d67c1530576a4b3892"
            "/FAST25-release/traces/conversation_trace.jsonl"
        )
        assert trace.is_installed()

    def test_rejects_a_checksum_mismatch(self, tmp_path, monkeypatch):
        trace = _trace(tmp_path, monkeypatch)
        with pytest.raises(mooncake_workload.MooncakeInstallError, match="not the published"):
            trace.install(_source(tmp_path, DATA + b"\n"))
        assert not trace.is_installed()
        assert list(trace.path.parent.iterdir()) == []

    def test_reports_a_failed_download(self, tmp_path, monkeypatch):
        trace = _trace(tmp_path, monkeypatch)
        with patch.object(session_trace.requests, "get", side_effect=requests.ConnectionError("down")):
            with pytest.raises(mooncake_workload.MooncakeInstallError, match="could not fetch the Mooncake"):
                trace.install()


class TestTraceWindow:
    def test_counts_the_whole_trace(self, tmp_path):
        window = mooncake_workload.trace_window(_source(tmp_path))
        assert (window.requests, window.replayed, window.span_s) == (4, 4, 3.0)

    def test_offsets_are_inclusive_and_max_isl_leaves_out_longer_inputs(self, tmp_path):
        window = mooncake_workload.trace_window(_source(tmp_path), start_ms=1000, end_ms=2000, max_isl=8000)
        assert (window.requests, window.replayed, window.span_s) == (2, 1, 3.0)
        assert window.prompt_tokens == 100

    @pytest.mark.parametrize(
        ("start_ms", "tokens_per_s", "max_isl", "end_ms", "speed"),
        [
            (0, 7500, None, 1000, 0.5),  # the first two requests, 15,000 tokens, over 2 s
            (0, 3100, 8000, 3000, 1.5),  # without the 9,000-token request, its window reaches the last one
            (1000, 4550, None, 2000, 0.5),
        ],
    )
    def test_the_window_holding_a_load_and_the_speed_that_sends_it(
        self, tmp_path, start_ms, tokens_per_s, max_isl, end_ms, speed
    ):
        found = mooncake_workload.window_for_load(_source(tmp_path), start_ms, 2, tokens_per_s, max_isl)
        assert found == (end_ms, speed)

    @pytest.mark.parametrize(("tokens_per_s", "match"), [(2000, "less than the first request"), (8000, "fewer than")])
    def test_a_load_under_the_first_request_or_over_the_trace_fails(self, tmp_path, tokens_per_s, match):
        with pytest.raises(ValueError, match=match):
            mooncake_workload.window_for_load(_source(tmp_path), 0, 2, tokens_per_s)

    def test_a_trace_out_of_time_order_fails(self, tmp_path):
        data = "".join(json.dumps(request) + "\n" for request in [REQUESTS[1], REQUESTS[0]]).encode()
        with pytest.raises(ValueError, match="out of time order at 0 ms"):
            mooncake_workload.window_for_load(_source(tmp_path, data), 0, 2, 7600)

    @pytest.mark.parametrize(
        ("start_ms", "end_ms", "speed", "requests", "end"),
        [
            (0, None, 2, [(0, [0]), (500, [0, 1]), (1000, [2]), (1500, [3])], None),
            (1000, 3000, 0.3, [(0, [0, 1]), (3333, [2]), (6666, [3])], 6666),
            (1000, 2000, 1, [(0, [0, 1]), (1000, [2])], 1000),
        ],
    )
    def test_a_window_at_another_speed_keeps_its_requests_from_its_start(
        self, tmp_path, start_ms, end_ms, speed, requests, end
    ):
        out = tmp_path / "at_speed.jsonl"
        assert mooncake_workload.replay_at_speed(_source(tmp_path), start_ms, end_ms, speed, out) == end
        written = [json.loads(line) for line in out.read_text().splitlines()]
        assert [(request["timestamp"], request["hash_ids"]) for request in written] == requests


class TestExpectedHitRate:
    """Prompts of whole 512-token blocks, each block's id a number; vLLM computes a prompt's last token."""

    @staticmethod
    def _rate(tmp_path, *prompts, **sizes):
        requests = [
            {"timestamp": n, "input_length": 512 * len(blocks) + 1, "hash_ids": blocks}
            for n, blocks in enumerate(prompts)
        ]
        source = _source(tmp_path, "".join(json.dumps(request) + "\n" for request in requests).encode())
        rate = mooncake_workload.expected_hit_rate(
            source, **{"prefill_workers": 1, "gpu_cache_tokens": math.inf, **sizes}
        )
        return rate.gpu_tokens // 512, rate.store_tokens // 512

    def test_one_unlimited_cache_hits_the_leading_blocks_an_earlier_request_sent(self, tmp_path):
        assert self._rate(tmp_path, [0, 1], [7], [0, 1, 2], [7, 0, 1], [0, 3, 2]) == (6, 0)

    def test_workers_take_turns_and_share_only_the_store(self, tmp_path):
        prompts = ([0, 1], [0, 1], [0, 1, 2], [0, 1, 2])
        assert self._rate(tmp_path, *prompts, prefill_workers=2) == (4, 0)
        assert self._rate(tmp_path, *prompts, prefill_workers=2, store_cache_tokens=math.inf) == (4, 3)

    def test_a_full_gpu_evicts_the_least_recently_used_and_a_prompts_end_first(self, tmp_path):
        prompts = ([0, 1], [2], [0, 1])
        assert self._rate(tmp_path, *prompts, gpu_cache_tokens=3 * 512) == (2, 0)
        assert self._rate(tmp_path, *prompts, gpu_cache_tokens=2 * 512) == (1, 0)
        assert self._rate(tmp_path, *prompts, gpu_cache_tokens=2 * 512, store_cache_tokens=math.inf) == (1, 1)

    def test_the_store_evicts_the_oldest_5_percent_above_its_high_watermark(self, tmp_path):
        full = [[block] for block in range(90)]  # a store of 100 blocks takes 90, then keeps 85 of 91
        sizes = {"gpu_cache_tokens": 0, "store_cache_tokens": 100 * 512}
        assert self._rate(tmp_path, *full, [0], **sizes) == (0, 1)
        assert self._rate(tmp_path, *full, [90], [5], **sizes) == (0, 0)
        assert self._rate(tmp_path, *full, [90], [6], **sizes) == (0, 1)

    def test_the_shares_are_of_all_prompt_tokens_and_add_up(self, tmp_path):
        source = _source(
            tmp_path,
            b"""{"timestamp": 0, "input_length": 600, "hash_ids": [0, 1]}
            {"timestamp": 1, "input_length": 600, "hash_ids": [0, 1]}""",
        )
        rate = mooncake_workload.expected_hit_rate(
            source, prefill_workers=1, gpu_cache_tokens=512, store_cache_tokens=math.inf
        )
        assert (rate.prompt_tokens, rate.gpu_tokens, rate.store_tokens) == (1200, 512, 87)
        assert rate.gpu + rate.store == pytest.approx(rate.total) == pytest.approx(599 / 1200)

    def test_counts_the_requests_the_window_does(self, tmp_path):
        requests = [
            {"timestamp": n, "input_length": length, "hash_ids": [0, 1]}
            for n, length in enumerate((1025, 1026, 9000, 1027, 1028))
        ]
        source = _source(tmp_path, "".join(json.dumps(request) + "\n" for request in requests).encode())
        window = {"start_ms": 1, "end_ms": 3, "max_isl": 8000}
        rate = mooncake_workload.expected_hit_rate(source, **window, prefill_workers=1, gpu_cache_tokens=math.inf)
        assert (rate.prompt_tokens, rate.gpu_tokens) == (1026 + 1027, 1024)
        assert mooncake_workload.trace_window(source, **window).replayed == 2

    def test_no_requests_have_no_hit_rate(self):
        rate = mooncake_workload.ExpectedHitRate()
        assert (rate.gpu, rate.store, rate.total) == (None, None, None)

    @pytest.mark.parametrize("size", [{"prefill_workers": 0}, {"gpu_cache_tokens": -1}, {"store_cache_tokens": -1}])
    def test_rejects_sizes_that_cannot_be(self, tmp_path, size):
        with pytest.raises(ValueError, match="at least 1 prefill worker"):
            self._rate(tmp_path, [0], **size)


def test_the_workload_reports_no_sessions():
    assert mooncake_workload.MooncakeWorkload.workload_name == "Mooncake"
    assert not mooncake_workload.MooncakeWorkload.has_sessions
