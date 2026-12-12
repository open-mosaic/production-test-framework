# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the Copilot coding agent trace: its download and its sessions as TraceLab rows."""

import gzip
import hashlib
import io
import json
import tarfile
from unittest.mock import MagicMock, patch

import pytest
import requests

from production_test_framework.workload import copilot_trace, session_trace


def _call(timestamp, prompt, completion=10, cached=0, duration_ms=1000.0, initiator="agent"):
    return {
        "timestamp": timestamp,
        "duration_ms": duration_ms,
        "initiator_type": initiator,
        "model": "Model A",
        "tokens": {"prompt": prompt, "completion": completion, "cached": cached},
    }


def _session(session_id, *turns):
    return {"session_id": session_id, "date": "2026-06-06", "turns": [{"llm_calls": list(calls)} for calls in turns]}


def _archive(*sessions, shard="date=2026-06-06/shard-0000.jsonl.gz"):
    lines = "".join(json.dumps(session) + "\n" for session in sessions).encode()
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        for name, payload in ((shard, gzip.compress(lines)), ("date=2026-06-06/manifest.json", b"{}")):
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))
    return data.getvalue()


def _trace(tmp_path, data, monkeypatch):
    monkeypatch.setitem(copilot_trace.COPILOT_DAYS, "2026-06-06", hashlib.sha256(data).hexdigest())
    return copilot_trace.CopilotTrace(root=tmp_path / "home")


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


class TestTracelabRows:
    def test_orders_calls_by_start_across_turns(self):
        session = _session(
            "s",
            [_call("2026-06-06T00:00:10.000000000Z", 100, initiator="user")],
            [_call("2026-06-06T00:00:05.000000000Z", 50, initiator="user")],
        )
        rows = copilot_trace.tracelab_rows(session)
        assert [row["input_tokens_total"] for row in rows] == [50, 100]
        assert [row["round_index"] for row in rows] == [0, 1]

    def test_a_call_starts_its_duration_before_its_timestamp(self):
        (row,) = copilot_trace.tracelab_rows(
            _session("s", [_call("2026-06-06T01:18:40.123456789Z", 100, duration_ms=5886.4, initiator="user")])
        )
        assert row["timing_events"] == [
            {"event_type": "user_message", "timestamp": "2026-06-06T01:18:34.237056Z"},
            {"event_type": "text", "timestamp": "2026-06-06T01:18:40.123456Z"},
        ]

    def test_follow_up_calls_start_on_a_tool_result(self):
        rows = copilot_trace.tracelab_rows(
            _session("s", [_call("2026-06-06T00:00:01Z", 100, initiator="user"), _call("2026-06-06T00:00:05Z", 120)])
        )
        assert [row["timing_events"][0]["event_type"] for row in rows] == ["user_message", "tool_result"]

    @pytest.mark.parametrize(
        ("cached", "prefix"),
        [(90, 90), (500, 100), (0, 0)],
        ids=["cached", "capped-at-previous-prompt", "uncached"],
    )
    def test_cached_tokens_are_the_prefix_shared_with_the_previous_call(self, cached, prefix):
        rows = copilot_trace.tracelab_rows(
            _session("s", [_call("2026-06-06T00:00:01Z", 100), _call("2026-06-06T00:00:05Z", 120, cached=cached)])
        )
        assert rows[1]["prefix_tokens"] == prefix
        assert rows[1]["newly_append_tokens"] == 120 - prefix

    def test_the_first_call_shares_no_prefix(self):
        (row,) = copilot_trace.tracelab_rows(_session("s", [_call("2026-06-06T00:00:01Z", 100, cached=80)]))
        assert row["prefix_tokens"] == 0

    def test_leaves_out_calls_with_no_prompt(self):
        rows = copilot_trace.tracelab_rows(
            _session("s", [_call("2026-06-06T00:00:01Z", 0), _call("2026-06-06T00:00:05Z", 120)])
        )
        assert [row["input_tokens_total"] for row in rows] == [120]

    @pytest.mark.parametrize(
        "timestamp",
        [
            "2026-06-06T00:00:01.500000000Z",
            "2026-06-06T00:00:01.5+00:00",
            "2026-06-06T02:00:01.5+02:00",
            "2026-06-06T00:00:01.5",
        ],
    )
    def test_reads_timestamps_with_any_offset_as_utc(self, timestamp):
        (row,) = copilot_trace.tracelab_rows(_session("s", [_call(timestamp, 100, duration_ms=500)]))
        assert [event["timestamp"] for event in row["timing_events"]] == [
            "2026-06-06T00:00:01Z",
            "2026-06-06T00:00:01.500000Z",
        ]

    @pytest.mark.parametrize("session_id", [None, ""])
    def test_rejects_a_session_without_an_id(self, session_id):
        with pytest.raises(ValueError, match="no session_id"):
            copilot_trace.tracelab_rows(_session(session_id, [_call("2026-06-06T00:00:01Z", 100)]))

    def test_rows_validate_as_tracelab_sessions(self, tmp_path):
        rows = copilot_trace.tracelab_rows(
            _session("s", [_call("2026-06-06T00:00:01Z", 100), _call("2026-06-06T00:00:05Z", 300, completion=50)])
        )
        trace = tmp_path / "rows.jsonl.gz"
        with gzip.open(trace, "wt", encoding="utf-8") as out:
            out.writelines(json.dumps(row) + "\n" for row in rows)
        summary = session_trace.write_sessions(trace, tmp_path / "out.jsonl.gz", max_context=1000)
        assert (summary.sessions, summary.rounds, summary.longest_call) == (1, 2, 350)


class TestCopilotTrace:
    def test_rejects_a_day_the_release_lacks(self):
        with pytest.raises(ValueError, match="no day '2026-07-01'"):
            copilot_trace.CopilotTrace(day="2026-07-01")

    def test_converts_a_local_archive_and_records_it(self, tmp_path, monkeypatch):
        data = _archive(
            _session("a", [_call("2026-06-06T00:00:01Z", 100)]),
            _session("empty", [_call("2026-06-06T00:00:01Z", 0)]),
        )
        source = tmp_path / "date.2026-06-06.tar.gz"
        source.write_bytes(data)
        trace = _trace(tmp_path, data, monkeypatch)
        assert trace.install(source) is True
        assert [row["session_id"] for row in _read(trace.path)] == ["a"]
        assert json.loads(trace.marker.read_text())["sessions"] == 1
        assert not list(trace.path.parent.glob("*.partial"))
        assert trace.install(source) is False

    def test_skips_malformed_sessions(self, tmp_path, monkeypatch):
        no_tokens = _call("2026-06-06T00:00:01Z", 100)
        no_tokens["tokens"] = [100]
        data = _archive(
            _session("a", [_call("2026-06-06T00:00:01Z", 100)]),
            _session("nan", [_call("2026-06-06T00:00:01Z", 100, duration_ms=float("nan"))]),
            _session("no-tokens", [no_tokens]),
            _session("bad-time", [_call("yesterday", 100)]),
            _session(None, [_call("2026-06-06T00:00:01Z", 100)]),
            ["not", "a", "session"],
        )
        source = tmp_path / "date.2026-06-06.tar.gz"
        source.write_bytes(data)
        trace = _trace(tmp_path, data, monkeypatch)
        assert trace.install(source) is True
        assert [row["session_id"] for row in _read(trace.path)] == ["a"]
        marker = json.loads(trace.marker.read_text())
        assert (marker["sessions"], marker["skipped_sessions"]) == (1, 5)
        assert not list(trace.path.parent.glob("*.partial"))

    def test_leaves_another_installs_partial_files_alone(self, tmp_path, monkeypatch):
        data = _archive(_session("a", [_call("2026-06-06T00:00:01Z", 100)]))
        source = tmp_path / "date.2026-06-06.tar.gz"
        source.write_bytes(data)
        trace = _trace(tmp_path, data, monkeypatch)
        trace.path.parent.mkdir(parents=True)
        others = [
            trace.path.with_name(f"{trace.archive_name}.other.partial"),
            trace.path.with_name(f"{trace.path.name}.other.partial"),
        ]
        for other in others:
            other.write_bytes(b"in progress")
        assert trace.install(source) is True
        assert [other.read_bytes() for other in others] == [b"in progress", b"in progress"]
        assert sorted(trace.path.parent.glob("*.partial")) == sorted(others)

    def test_a_new_conversion_converts_the_day_again(self, tmp_path, monkeypatch):
        data = _archive(_session("a", [_call("2026-06-06T00:00:01Z", 100)]))
        source = tmp_path / "date.2026-06-06.tar.gz"
        source.write_bytes(data)
        trace = _trace(tmp_path, data, monkeypatch)
        assert trace.install(source) is True
        assert json.loads(trace.marker.read_text())["conversion"] == copilot_trace.CONVERSION
        monkeypatch.setattr(copilot_trace, "CONVERSION", copilot_trace.CONVERSION + 1)
        assert not trace.is_installed()
        assert trace.install(source) is True
        assert trace.is_installed()

    def test_downloads_the_day(self, tmp_path, monkeypatch):
        data = _archive(_session("a", [_call("2026-06-06T00:00:01Z", 100)]))
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [data[:10], data[10:]]
        trace = _trace(tmp_path, data, monkeypatch)
        with patch.object(session_trace.requests, "get", return_value=response) as get:
            assert trace.install() is True
        assert get.call_args.args[0] == (
            "https://github.com/Azure/AzurePublicDataset/releases/download/ghcp-coding-agent-2026/date.2026-06-06.tar.gz"
        )
        assert trace.is_installed()

    def test_rejects_a_checksum_mismatch(self, tmp_path, monkeypatch):
        source = tmp_path / "date.2026-06-06.tar.gz"
        source.write_bytes(b"other")
        trace = _trace(tmp_path, b"archive", monkeypatch)
        with pytest.raises(copilot_trace.CopilotInstallError, match="SHA-256"):
            trace.install(source)
        assert not trace.is_installed()
        assert not list(trace.path.parent.glob("*.partial"))

    def test_reports_a_failed_download(self, tmp_path, monkeypatch):
        trace = _trace(tmp_path, b"archive", monkeypatch)
        with patch.object(session_trace.requests, "get", side_effect=requests.ConnectionError("down")):
            with pytest.raises(copilot_trace.CopilotInstallError, match="could not fetch"):
                trace.install()

    def test_reports_an_unreadable_archive(self, tmp_path, monkeypatch):
        source = tmp_path / "date.2026-06-06.tar.gz"
        source.write_bytes(b"not a tar")
        trace = _trace(tmp_path, b"not a tar", monkeypatch)
        with pytest.raises(copilot_trace.CopilotInstallError, match="could not read"):
            trace.install(source)
        assert not trace.path.exists()
        assert not list(trace.path.parent.glob("*.partial"))
