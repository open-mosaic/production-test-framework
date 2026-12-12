# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the TraceLab trace download."""

import hashlib
from unittest.mock import MagicMock, patch

import pytest
import requests

from production_test_framework.workload import session_trace, tracelab


def _trace(tmp_path, data=b"trace"):
    return tracelab.TraceLabTrace(root=tmp_path / "home", sha256=hashlib.sha256(data).hexdigest())


class TestTraceLabTrace:
    def test_copies_a_local_file_and_records_it(self, tmp_path):
        source = tmp_path / "local.jsonl.gz"
        source.write_bytes(b"trace")
        trace = _trace(tmp_path)
        assert trace.install(source) is True
        assert trace.path.read_bytes() == b"trace"
        assert trace.is_installed()
        assert trace.install(source) is False

    def test_downloads_the_release(self, tmp_path):
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [b"tr", b"ace"]
        trace = _trace(tmp_path)
        with patch.object(session_trace.requests, "get", return_value=response) as get:
            assert trace.install() is True
        assert get.call_args.args[0] == trace.url
        assert trace.path.read_bytes() == b"trace"

    def test_rejects_a_checksum_mismatch(self, tmp_path):
        source = tmp_path / "local.jsonl.gz"
        source.write_bytes(b"other")
        trace = _trace(tmp_path)
        with pytest.raises(tracelab.TraceLabInstallError, match="SHA-256"):
            trace.install(source)
        assert not trace.path.exists()
        assert not trace.is_installed()

    def test_reports_a_failed_download(self, tmp_path):
        trace = _trace(tmp_path)
        with (
            patch.object(session_trace.requests, "get", side_effect=requests.ConnectionError("down")),
            pytest.raises(tracelab.TraceLabInstallError, match="down"),
        ):
            trace.install()
        assert not list(trace.path.parent.iterdir())

    def test_a_changed_checksum_reinstalls(self, tmp_path):
        source = tmp_path / "local.jsonl.gz"
        source.write_bytes(b"trace")
        _trace(tmp_path).install(source)
        assert not _trace(tmp_path, b"newer").is_installed()


def test_keeps_exporting_the_session_writer():
    assert tracelab.write_sessions is session_trace.write_sessions
    assert tracelab.SessionSummary is session_trace.SessionSummary
    assert issubclass(tracelab.TraceLabInstallError, session_trace.TraceInstallError)
