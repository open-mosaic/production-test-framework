# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the Alibaba Bailian traces: their download and conversion to the Mooncake format."""

import hashlib
import json
import math
from unittest.mock import MagicMock, patch

import pytest

from production_test_framework.workload import bailian_trace, mooncake_workload, session_trace

REQUESTS = [
    {"chat_id": 0, "parent_chat_id": -1, "timestamp": 0.0, "input_length": 30, "output_length": 5, "type": "coder"},
    {"chat_id": 1, "parent_chat_id": 0, "timestamp": 1.0015, "input_length": 50, "output_length": 9, "type": "coder"},
]
HASH_IDS = [[0, 1], [0, 1, 2, 3]]
DATA = "".join(
    json.dumps({**request, "turn": turn, "hash_ids": ids}) + "\n"
    for turn, (request, ids) in enumerate(zip(REQUESTS, HASH_IDS, strict=True), start=1)
).encode()


def _trace(tmp_path, monkeypatch, data=DATA):
    monkeypatch.setitem(bailian_trace.BAILIAN_TRACES, "qwen_coder", hashlib.sha256(data).hexdigest())
    return bailian_trace.BailianTrace(root=tmp_path / "home")


def _source(tmp_path, data=DATA):
    source = tmp_path / "source.jsonl"
    source.write_bytes(data)
    return source


def test_rejects_a_trace_bailian_lacks():
    with pytest.raises(ValueError, match="qwen_coder, qwen_thinking, qwen_traceA, qwen_traceB"):
        bailian_trace.BailianTrace(name="conversation")


def test_each_request_of_a_chat_stands_alone_with_its_timestamp_in_ms(tmp_path, monkeypatch):
    trace = _trace(tmp_path, monkeypatch)
    assert trace.install(_source(tmp_path)) is True
    assert [json.loads(line) for line in trace.path.read_text().splitlines()] == [
        {"timestamp": 0, "input_length": 30, "output_length": 5, "hash_ids": [0, 1]},
        {"timestamp": 1002, "input_length": 50, "output_length": 9, "hash_ids": [0, 1, 2, 3]},
    ]
    assert trace.install(_source(tmp_path)) is False
    assert sorted(path.name for path in trace.path.parent.iterdir()) == ["installed.json", "qwen_coder_mooncake.jsonl"]


def test_a_converted_trace_is_windowed_as_mooncakes(tmp_path, monkeypatch):
    trace = _trace(tmp_path, monkeypatch)
    trace.install(_source(tmp_path))
    window = mooncake_workload.trace_window(trace.path, end_ms=2000, max_osl=8)
    assert (window.requests, window.replayed, window.capped) == (2, 2, 1)
    rate = mooncake_workload.expected_hit_rate(
        trace.path,
        end_ms=2000,
        prefill_workers=1,
        gpu_cache_tokens=math.inf,
        block_tokens=bailian_trace.BAILIAN_BLOCK_TOKENS,
    )
    assert rate.total == 32 / 80


def test_converts_again_when_the_conversion_changes(tmp_path, monkeypatch):
    trace = _trace(tmp_path, monkeypatch)
    trace.install(_source(tmp_path))
    monkeypatch.setattr(bailian_trace, "CONVERSION", bailian_trace.CONVERSION + 1)
    assert trace.install(_source(tmp_path)) is True


def test_downloads_the_trace_at_the_pinned_commit(tmp_path, monkeypatch):
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = [DATA]
    trace = _trace(tmp_path, monkeypatch)
    with patch.object(session_trace.requests, "get", return_value=response) as get:
        assert trace.install() is True
    assert get.call_args.args[0].endswith(f"/{bailian_trace.BAILIAN_COMMIT}/qwen_coder_blksz_16.jsonl")


@pytest.mark.parametrize(
    ("data", "published", "message"),
    [(DATA + b"\n", DATA, "not the published"), (b'{"timestamp": 1}\n', None, "could not read")],
)
def test_leaves_nothing_behind_when_the_trace_is_bad(tmp_path, monkeypatch, data, published, message):
    trace = _trace(tmp_path, monkeypatch, published or data)
    with pytest.raises(bailian_trace.BailianInstallError, match=message):
        trace.install(_source(tmp_path, data))
    assert not trace.is_installed()
    assert list(trace.path.parent.iterdir()) == []


def test_the_workload_reports_as_mooncakes():
    workload = bailian_trace.BailianWorkload
    assert issubclass(workload, mooncake_workload.MooncakeWorkload)
    assert (workload.workload_name, workload.prefix_block_tokens, workload.has_sessions) == ("Bailian", 512, False)
