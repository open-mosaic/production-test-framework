# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the LLM inference traces 2024: their download and conversion to the Mooncake format."""

import hashlib
import json
import math
from unittest.mock import MagicMock, patch

import pytest

from production_test_framework.workload import llm2024_trace, mooncake_workload, session_trace

DATA = (
    b"TIMESTAMP,ContextTokens,GeneratedTokens\n"
    b"2024-05-10 00:00:00.009930+00:00,2162,5\n"
    b"2024-05-10 00:00:01.011100+00:00,76,15\n"
    b"2024-05-10 00:00:02.509930+00:00,931,67\n"
)


def _trace(tmp_path, monkeypatch, data=DATA):
    file_name = llm2024_trace.LLM2024_TRACES["llm2024_code"][0]
    monkeypatch.setitem(llm2024_trace.LLM2024_TRACES, "llm2024_code", (file_name, hashlib.sha256(data).hexdigest()))
    return llm2024_trace.Llm2024Trace(root=tmp_path / "home")


def _source(tmp_path, data=DATA):
    source = tmp_path / "source.csv"
    source.write_bytes(data)
    return source


def test_rejects_a_trace_the_release_lacks():
    with pytest.raises(ValueError, match="llm2024_code, llm2024_conv"):
        llm2024_trace.Llm2024Trace(name="conversation")


def test_each_request_arrives_in_ms_from_the_first(tmp_path, monkeypatch):
    trace = _trace(tmp_path, monkeypatch)
    assert trace.install(_source(tmp_path)) is True
    assert [json.loads(line) for line in trace.path.read_text().splitlines()] == [
        {"timestamp": 0, "input_length": 2162, "output_length": 5},
        {"timestamp": 1001, "input_length": 76, "output_length": 15},
        {"timestamp": 2500, "input_length": 931, "output_length": 67},
    ]
    assert trace.install(_source(tmp_path)) is False
    names = sorted(path.name for path in trace.path.parent.iterdir())
    assert names == ["installed.json", "llm2024_code_mooncake.jsonl"]


def test_a_converted_trace_is_windowed_as_mooncakes_and_shares_no_prefix(tmp_path, monkeypatch):
    trace = _trace(tmp_path, monkeypatch)
    trace.install(_source(tmp_path))
    window = mooncake_workload.trace_window(trace.path, start_ms=1000, max_isl=1000, max_osl=20)
    assert (window.requests, window.replayed, window.capped, window.span_s) == (2, 2, 1, 2.5)
    rate = mooncake_workload.expected_hit_rate(trace.path, prefill_workers=1, gpu_cache_tokens=math.inf)
    assert (rate.prompt_tokens, rate.total) == (3169, 0)


def test_converts_again_when_the_conversion_changes(tmp_path, monkeypatch):
    trace = _trace(tmp_path, monkeypatch)
    trace.install(_source(tmp_path))
    monkeypatch.setattr(llm2024_trace, "CONVERSION", llm2024_trace.CONVERSION + 1)
    assert trace.install(_source(tmp_path)) is True


def test_downloads_the_trace_from_the_release(tmp_path, monkeypatch):
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = [DATA]
    trace = _trace(tmp_path, monkeypatch)
    with patch.object(session_trace.requests, "get", return_value=response) as get:
        assert trace.install() is True
    assert get.call_args.args[0].endswith("/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv")


@pytest.mark.parametrize(
    ("data", "published", "message"),
    [
        (DATA + b"\n", DATA, "not the published"),
        (b"TIMESTAMP,ContextTokens\n2024-05-10 00:00:00+00:00,5\n", None, "could not read"),
        (b"TIMESTAMP,ContextTokens,GeneratedTokens\nyesterday,5,1\n", None, "could not read"),
        (DATA.replace(b"00:00:02.5", b"00:00:00.0"), None, "not in time order"),
    ],
)
def test_leaves_nothing_behind_when_the_trace_is_bad(tmp_path, monkeypatch, data, published, message):
    trace = _trace(tmp_path, monkeypatch, published or data)
    with pytest.raises(llm2024_trace.Llm2024InstallError, match=message):
        trace.install(_source(tmp_path, data))
    assert not trace.is_installed()
    assert list(trace.path.parent.iterdir()) == []


def test_the_workload_reports_as_mooncakes_without_cached_ttft():
    workload = llm2024_trace.Llm2024Workload
    assert issubclass(workload, mooncake_workload.MooncakeWorkload)
    assert (workload.workload_name, workload.prefix_block_tokens, workload.has_sessions) == ("LLM 2024", None, False)
