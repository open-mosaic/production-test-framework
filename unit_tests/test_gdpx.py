# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the GDPx transcripts, their conversion to Weka traces, and the GDPx report."""

import gzip
import json
import zipfile
from unittest.mock import MagicMock, patch

import pytest

from production_test_framework.reporting import agentx as report_agentx
from production_test_framework.reporting.formatting import ReportFormat
from production_test_framework.reporting.report import Reporter
from production_test_framework.workload import gdpx_workload as gdpx
from production_test_framework.workload.agentx_workload import AgentxHarness, AgentxResult
from production_test_framework.workload.workload import WorkloadResult, WorkloadStatus

NAME = "gdpx-lead_lag/glm-5-3-2/transcript.0a1b2c.jsonl.gz"


def _text(chars):
    return [{"type": "text", "text": "x" * chars}]


def _call(seq, out_chars=40, **fields):
    return {
        "kind": "model_call",
        "call_seq": seq,
        "model": "glm-5-3",
        "usage": {},
        "content": _text(out_chars),
        **fields,
    }


def _write(root, name, records):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as out:
        for idx, record in enumerate(records):
            out.write(json.dumps({"idx": idx, **record}) + "\n")
    return gdpx.Transcript.parse(root, path)


def _session(*records):
    return [
        {"kind": "session_start", "session_id": "s-1"},
        {"kind": "config", "model": "glm-5-3", "system_prompt": "s" * 400},
        {"kind": "user_turn", "content": _text(400)},
        *records,
    ]


class TestTranscripts:
    def test_names_give_task_model_rollout_and_subagent(self, tmp_path):
        main = _write(tmp_path, NAME, _session())
        sub = _write(tmp_path, "gdpx-lead_lag/glm-5-3-2/transcript.subagent-3.ff.jsonl.gz", _session())
        assert (main.task, main.model, main.rollout, main.subagent) == ("lead_lag", "glm-5-3", 2, None)
        assert sub.subagent == 3
        assert sub.name == "lead_lag-glm-5-3-2-subagent-3"

    def test_other_files_are_not_transcripts(self, tmp_path):
        assert _write(tmp_path, "gdpx-a/glm-5-3-1/notes.jsonl.gz", []) is None

    def test_selection_by_task_and_model(self, tmp_path):
        found = [
            _write(tmp_path, "gdpx-a/glm-5-3-1/transcript.01.jsonl.gz", []),
            _write(tmp_path, "gdpx-a/gpt-6-sol-1/transcript.02.jsonl.gz", []),
            _write(tmp_path, "gdpx-b/glm-5-3-1/transcript.03.jsonl.gz", []),
        ]
        assert gdpx.select_transcripts(found) == found
        assert [t.path.name for t in gdpx.select_transcripts(found, ["a"], ["glm-5-3"])] == ["transcript.01.jsonl.gz"]

    def test_selecting_an_unknown_task_names_the_known_ones(self, tmp_path):
        found = [_write(tmp_path, "gdpx-a/glm-5-3-1/transcript.01.jsonl.gz", [])]
        with pytest.raises(ValueError, match="task nope; there are: a"):
            gdpx.select_transcripts(found, tasks=["nope"])

    def test_links_are_read_from_the_pages_escaped_data(self):
        page = (
            r'push([1,"{\"url\":\"https://blob.example/r/1.jsonl.gz\",\"name\":\"' + NAME + r"\"},"
            r"{\"url\":\"https://blob.example/x\",\"name\":\"../etc/passwd\"},"
            r"{\"url\":\"http://plain.example/2\",\"name\":\"" + NAME + r'\"}"])'
        )
        assert gdpx.transcript_links(page) == [("https://blob.example/r/1.jsonl.gz", NAME)]


class TestInstall:
    def test_unpacks_only_transcripts_from_the_zip(self, tmp_path):
        archive = tmp_path / "gdpx.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr(NAME, b"data")
            zipped.writestr("../escape.jsonl.gz", b"no")
        transcripts = gdpx.GdpxTranscripts(tmp_path / "home")
        assert transcripts.install(archive) is True
        assert (transcripts.directory / NAME).read_bytes() == b"data"
        assert not (tmp_path / "home" / "escape.jsonl.gz").exists()
        assert transcripts.is_installed()
        assert transcripts.install(archive) is False

    def test_a_missing_transcript_means_not_installed(self, tmp_path):
        archive = tmp_path / "gdpx.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr(NAME, b"data")
        transcripts = gdpx.GdpxTranscripts(tmp_path / "home")
        transcripts.install(archive)
        (transcripts.directory / NAME).unlink()
        assert not transcripts.is_installed()

    def test_downloads_each_linked_transcript(self, tmp_path):
        page = MagicMock(text=r"{\"url\":\"https://blob.example/1\",\"name\":\"" + NAME + r"\"}")
        blob = MagicMock(content=b"gz")
        with patch.object(gdpx.requests, "get", side_effect=[page, blob]) as get:
            assert gdpx.GdpxTranscripts(tmp_path).install() is True
        assert [call.args[0] for call in get.call_args_list] == [gdpx.ROLLOUTS_URL, "https://blob.example/1"]
        assert (tmp_path / "transcripts" / NAME).read_bytes() == b"gz"

    def test_a_page_with_no_links_fails(self, tmp_path):
        with patch.object(gdpx.requests, "get", return_value=MagicMock(text="nothing")):
            with pytest.raises(gdpx.GdpxInstallError, match="no GDPx transcripts"):
                gdpx.GdpxTranscripts(tmp_path).install()


class TestWekaTrace:
    def test_each_call_reads_the_context_so_far_with_a_shared_prefix(self, tmp_path):
        transcript = _write(
            tmp_path,
            NAME,
            _session(
                _call(1),
                {"kind": "tool_result", "content": _text(1200)},
                _call(2, usage={"output_tokens": 77}),
            ),
        )
        trace = gdpx.weka_trace(transcript, 100_000)
        first, second = trace["requests"]
        assert trace["id"] == "s-1"
        assert trace["models"] == ["glm-5-3"]
        assert (first["in"], first["out"]) == (256, 10)
        assert second["in"] == 512
        assert second["out"] == 77
        assert second["hash_ids"][: len(first["hash_ids"])] == first["hash_ids"]
        assert len(second["hash_ids"]) * gdpx.BLOCK_SIZE == second["in"]

    def test_compaction_starts_a_context_sharing_nothing(self, tmp_path):
        transcript = _write(
            tmp_path,
            NAME,
            _session(_call(1), {"kind": "context_compaction", "tokens_after": 100}, _call(2)),
        )
        first, second = gdpx.weka_trace(transcript, 100_000)["requests"]
        assert second["in"] == 128
        assert not set(first["hash_ids"]) & set(second["hash_ids"])

    def test_cut_before_the_first_call_that_does_not_fit(self, tmp_path):
        transcript = _write(
            tmp_path,
            NAME,
            _session(_call(1), _call(2), {"kind": "tool_result", "content": _text(4000)}, _call(3)),
        )
        assert len(gdpx.weka_trace(transcript, 1000)["requests"]) == 2

    def test_too_few_calls_fit_for_a_trace(self, tmp_path):
        assert gdpx.weka_trace(_write(tmp_path, NAME, _session(_call(1))), 100_000) is None

    def test_recorded_times_become_start_offsets_and_gaps(self, tmp_path):
        transcript = _write(
            tmp_path,
            NAME,
            _session(
                _call(
                    1,
                    requested_at="2026-10-31T08:00:00Z",
                    first_token_at="2026-10-31T08:00:01Z",
                    completed_at="2026-10-31T08:00:04Z",
                ),
                _call(2, requested_at="2026-10-31T08:00:10Z", completed_at="2026-10-31T08:00:12Z"),
                _call(3),
            ),
        )
        first, second, third = gdpx.weka_trace(transcript, 100_000)["requests"]
        assert (first["t"], first["type"], first["ttft"], first["api_time"]) == (0.0, "s", 1.0, 4.0)
        assert (second["t"], second["type"], second["think_time"]) == (10.0, "n", 6.0)
        assert third["t"] == 12.0
        assert "api_time" not in third

    def test_written_traces_are_summarized(self, tmp_path):
        long = _write(
            tmp_path, NAME, _session(_call(1), _call(2), {"kind": "user_turn", "content": _text(9000)}, _call(3))
        )
        short = _write(tmp_path, "gdpx-b/glm-5-3-1/transcript.01.jsonl.gz", _session(_call(1)))
        summary = gdpx.write_weka_traces([long, short], tmp_path / "out", 1000)
        assert (summary.traces, summary.requests, summary.calls, summary.truncated) == (1, 2, 4, 1)
        assert summary.skipped == [short.name]
        assert json.loads((tmp_path / "out" / f"{long.name}.json").read_text())["hash_id_scope"] == "local"


class TestReportGdpx:
    def test_titles_name_gdpx(self, tmp_path):
        workload = gdpx.GdpxWorkload(
            harness=AgentxHarness(root=tmp_path / "home"),
            aiperf_options={"concurrency": 4, "custom_dataset_type": "weka_trace"},
            run_dir=tmp_path / "run",
            plots=False,
        )
        report = Reporter(tmp_path / "report.html", fmt=ReportFormat.HTML)
        report.start_test("t.py::a")
        report_agentx.report_agentx_configuration(report, workload)
        result = AgentxResult(run_dir=tmp_path, artifact_dir=tmp_path, aggregate={})
        report_agentx.report_agentx_result(report, workload, WorkloadResult(0.0, 1.0, result, WorkloadStatus.COMPLETED))
        report.flush()
        html = report.path.read_text(encoding="utf-8")
        assert "Workload configuration -- GDPx" in html
        assert "GDPx harness" in html
        assert "Workload result -- GDPx" in html
        assert "-- AgentX" not in html
