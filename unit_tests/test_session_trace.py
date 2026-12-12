# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the sessions written for replay."""

import gzip
import json

import pytest

from production_test_framework.workload import session_trace


def _row(session, index, tokens_in=100, tokens_out=10):
    return {"session_id": session, "round_index": index, "input_tokens_total": tokens_in, "output_tokens": tokens_out}


def _write_trace(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    return path


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


class TestWriteSessions:
    def test_groups_each_session_in_round_order(self, tmp_path):
        trace = _write_trace(
            tmp_path / "t.jsonl.gz",
            [_row("a", 1), _row("b", 0), _row("a", 0), _row("b", 1), _row("a", 2)],
        )
        summary = session_trace.write_sessions(trace, tmp_path / "out" / "s.jsonl.gz", max_context=1000)
        rows = _read(summary.path)
        assert [(row["session_id"], row["round_index"]) for row in rows] == [
            ("a", 0),
            ("a", 1),
            ("a", 2),
            ("b", 0),
            ("b", 1),
        ]
        assert (summary.sessions, summary.rounds, summary.trace_sessions, summary.fitting_sessions) == (2, 5, 2, 2)

    def test_drops_sessions_with_a_call_over_the_context(self, tmp_path):
        trace = _write_trace(
            tmp_path / "t.jsonl.gz",
            [_row("a", 0), _row("long", 0), _row("long", 1, tokens_in=995, tokens_out=10)],
        )
        summary = session_trace.write_sessions(trace, tmp_path / "s.jsonl.gz", max_context=1000)
        assert {row["session_id"] for row in _read(summary.path)} == {"a"}
        assert (summary.fitting_sessions, summary.longest_call) == (1, 110)

    def test_drops_sessions_that_record_no_tokens(self, tmp_path):
        trace = _write_trace(
            tmp_path / "t.jsonl.gz",
            [_row("a", 0), _row("empty", 0, tokens_in=0, tokens_out=0), _row("empty", 1, tokens_in=0, tokens_out=0)],
        )
        summary = session_trace.write_sessions(trace, tmp_path / "s.jsonl.gz", max_context=1000)
        assert {row["session_id"] for row in _read(summary.path)} == {"a"}
        assert (summary.trace_sessions, summary.fitting_sessions) == (2, 1)

    def test_spreads_a_session_limit_over_the_trace(self, tmp_path):
        trace = _write_trace(tmp_path / "t.jsonl.gz", [_row(str(n), 0) for n in range(10)])
        summary = session_trace.write_sessions(trace, tmp_path / "s.jsonl.gz", max_context=1000, sessions=3)
        assert [row["session_id"] for row in _read(summary.path)] == ["0", "3", "6"]
        assert summary.sessions == 3

    def test_writes_no_sessions_when_asked_for_none(self, tmp_path):
        trace = _write_trace(tmp_path / "t.jsonl.gz", [_row(str(n), 0) for n in range(3)])
        summary = session_trace.write_sessions(trace, tmp_path / "s.jsonl.gz", max_context=1000, sessions=0)
        assert _read(summary.path) == []
        assert (summary.sessions, summary.fitting_sessions) == (0, 3)

    def test_rejects_a_negative_session_count(self, tmp_path):
        trace = _write_trace(tmp_path / "t.jsonl.gz", [_row("a", 0)])
        with pytest.raises(ValueError, match="at least 0"):
            session_trace.write_sessions(trace, tmp_path / "s.jsonl.gz", max_context=1000, sessions=-1)


def test_each_install_writes_its_own_partial_file(tmp_path):
    path = tmp_path / "rows.jsonl.gz"
    first, second = session_trace.partial_path(path), session_trace.partial_path(path)
    assert first != second
    assert first.parent == path.parent and first.name.startswith("rows.jsonl.gz.") and first.suffix == ".partial"
