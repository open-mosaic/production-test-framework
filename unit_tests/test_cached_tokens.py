# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for TTFT by cached prompt tokens."""

import json
from unittest.mock import MagicMock

from production_test_framework.reporting.cached_tokens import (
    NO_USAGE,
    CachedRequest,
    cached_requests,
    cached_share,
    cached_ttft_rows,
    grouped_ttft_rows,
    report_cached_ttft,
    report_grouped_ttft,
)


def _record(sent_s: float, ttft: float, prompt: int | None, cached: int | None, phase: str = "profiling") -> dict:
    metrics = {
        "time_to_first_token": ttft,
        "usage_prompt_tokens": prompt,
        "usage_prompt_cache_read_tokens": cached,
    }
    return {
        "metadata": {"request_start_ns": int(sent_s * 1e9), "benchmark_phase": phase},
        "metrics": {name: {"value": value} for name, value in metrics.items() if value is not None},
    }


def _export(tmp_path, *records):
    path = tmp_path / "profile_export.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def test_a_missing_count_is_a_miss_when_others_have_one(tmp_path):
    path = _export(
        tmp_path, _record(5, 900, 1000, None), _record(7, 100, 1000, 512), _record(1, 1, 1, 1, phase="warmup")
    )
    assert cached_requests(path) == [CachedRequest(0.0, 900, 1000, 0), CachedRequest(2.0, 100, 1000, 512)]


def test_a_line_that_does_not_parse_is_left_out_alone(tmp_path):
    path = _export(tmp_path, _record(5, 900, 1000, 0), _record(7, 100, 1000, 512))
    path.write_text(path.read_text() + '["not a record"]\n{"metadata": {"request_start_ns": 9')
    assert cached_requests(path) == [CachedRequest(0.0, 900, 1000, 0), CachedRequest(2.0, 100, 1000, 512)]


def test_no_count_at_all_is_not_taken_for_misses(tmp_path):
    reporter = MagicMock()
    report_cached_ttft(reporter, _export(tmp_path, _record(0, 900, 1000, None)), 512)
    reporter.note.assert_called_once_with(NO_USAGE)
    reporter.table.assert_not_called()
    assert cached_requests(tmp_path / "missing.jsonl") == []


def test_the_share_of_prompt_tokens_found_cached():
    requests = [CachedRequest(0, 1, 1000, 512), CachedRequest(1, 1, 3000, 0)]
    assert cached_share(requests) == 512 / 4000
    assert cached_share([]) is None


def test_rows_split_at_one_block():
    requests = [CachedRequest(0, 900, 1000, 0), CachedRequest(1, 500, 2000, 512), CachedRequest(2, 100, 3000, 1024)]
    assert cached_ttft_rows(requests, 512) == [
        ["none (miss)", "1", "1,000", "0", "900", "900"],
        ["up to 512", "1", "2,000", "512", "500", "500"],
        ["over 512", "1", "3,000", "1,024", "100", "100"],
    ]


def test_the_report_has_the_table_and_the_plot(tmp_path):
    reporter = MagicMock()
    report_cached_ttft(reporter, _export(tmp_path, _record(0, 900, 1000, 0), _record(1, 90, 1000, 1000)), 512)
    reporter.table.assert_called_once()
    assert reporter.figure.call_args.args[0].count("<svg") == 3


def test_rows_by_the_group_of_each_requests_session():
    requests = [
        CachedRequest(0, 900, 1000, 0, "aider-000"),
        CachedRequest(1, 100, 3000, 3000, "aider-001"),
        CachedRequest(2, 50, 10, 0, "memgpt-000"),
    ]
    reusable = {"memgpt": None, "aider": 0.8, "miniswe": 0.9}
    assert grouped_ttft_rows(requests, lambda session: session.split("-")[0], reusable) == [
        ["memgpt", "1", "10", "-", "0.0%", "50", "50"],
        ["aider", "2", "2,000", "80.0%", "75.0%", "500", "820"],
    ]


def test_the_grouped_report_reads_the_sessions_or_says_why_not(tmp_path):
    reporter = MagicMock()
    record = _record(0, 900, 1000, 500)
    record["metadata"]["conversation_id"] = "aider-000"
    report_grouped_ttft(reporter, _export(tmp_path, record), "agent", lambda name: name[:5], {"aider": 0.5})
    assert reporter.table.call_args.args[1] == [["aider", "1", "1,000", "50.0%", "50.0%", "900", "900"]]
    report_grouped_ttft(reporter, tmp_path / "missing.jsonl", "agent", str, {})
    reporter.note.assert_called_once_with(NO_USAGE)
