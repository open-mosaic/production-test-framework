# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
SemiAnalysis GDPx rollout replay: the public GDPx task transcripts
(https://gdpx.semianalysis.com/rollouts) replayed against an OpenAI-compatible server as agentic
load, the way AgentX replays its traces.

GDPx grades whether frontier agents finish long tasks in SemiAnalysis's sandboxes; that score
cannot be reproduced here. What can be is the load those agents put on a server: each transcript
session becomes a Weka trace (:func:`weka_trace`) for aiperf's ``weka_trace`` loader, and the run
is AgentX's (:class:`GdpxWorkload`), scored the same way. A Weka trace holds token counts and KV
cache block hashes, not text, so aiperf synthesizes prompts that share prefixes as the agents'
contexts did.

Tokens are estimated from characters (:data:`CHARS_PER_TOKEN`), except each call's output
tokens, taken from the transcript's usage where it was recorded. A session is replayed up to the
first call that would not fit the server's context.
"""

import datetime as dt
import gzip
import json
import math
import re
import shutil
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from production_test_framework.workload.agentx_workload import AgentxWorkload
from production_test_framework.workload.harness import HarnessInstallError

__all__ = [
    "DEFAULT_GDPX_HOME",
    "ROLLOUTS_URL",
    "ConversionSummary",
    "GdpxInstallError",
    "GdpxTranscripts",
    "GdpxWorkload",
    "Transcript",
    "select_transcripts",
    "transcript_links",
    "weka_trace",
    "write_weka_traces",
]

ROLLOUTS_URL = "https://gdpx.semianalysis.com/rollouts"
DEFAULT_GDPX_HOME = Path("~/.cache/gdpx").expanduser()

DOWNLOAD_TIMEOUT = 120.0

CHARS_PER_TOKEN = 4
IMAGE_TOKENS = 1024
BLOCK_SIZE = 64

#: A trace needs this many calls for aiperf's replay to start part way through it.
MIN_REQUESTS = 2

#: ``gdpx-<task>/<model>-<rollout>/transcript.[subagent-<n>.]<digest>.jsonl.gz``
TRANSCRIPT_NAME = re.compile(
    r"gdpx-(?P<task>[a-z0-9][a-z0-9_-]*)/(?P<model>[a-z0-9][a-z0-9._-]*?)-(?P<rollout>\d+)/"
    r"transcript\.(?:subagent-(?P<subagent>\d+)\.)?[0-9a-f]+\.jsonl\.gz"
)

_LINK = re.compile(r'\{"url":"(https://[^"]+)","name":"([^"]+)"\}')

#: Records whose content the next model call reads.
_CONTEXT_KINDS = frozenset({"user_turn", "tool_result", "context_injection", "agent_join", "agent_message"})


class GdpxInstallError(HarnessInstallError):
    """The transcripts could not be fetched or unpacked; the message says which and why."""


def transcript_links(page: str) -> list[tuple[str, str]]:
    """``(url, name)`` of each transcript the rollouts page's download button zips."""
    links = _LINK.findall(page.replace('\\"', '"'))
    return sorted({(url, name) for url, name in links if TRANSCRIPT_NAME.fullmatch(name)}, key=lambda link: link[1])


@dataclass(frozen=True)
class Transcript:
    """One session's transcript: a rollout's main agent, or one of its subagents."""

    path: Path
    task: str
    model: str
    rollout: int
    subagent: int | None = None

    @classmethod
    def parse(cls, root: Path, path: Path) -> Transcript | None:
        match = TRANSCRIPT_NAME.fullmatch(path.relative_to(root).as_posix())
        if not match:
            return None
        subagent = match.group("subagent")
        return cls(
            path,
            match.group("task"),
            match.group("model"),
            int(match.group("rollout")),
            int(subagent) if subagent else None,
        )

    @property
    def name(self) -> str:
        suffix = f"-subagent-{self.subagent}" if self.subagent is not None else ""
        return f"{self.task}-{self.model}-{self.rollout}{suffix}"


@dataclass(frozen=True)
class GdpxTranscripts:
    """The public transcripts under *root*: downloaded, or unpacked from the site's zip, once."""

    root: Path = DEFAULT_GDPX_HOME

    @property
    def directory(self) -> Path:
        return self.root / "transcripts"

    @property
    def marker(self) -> Path:
        return self.root / "installed.json"

    def is_installed(self) -> bool:
        try:
            names = json.loads(self.marker.read_text(encoding="utf-8"))["transcripts"]
        except OSError, ValueError, KeyError, TypeError:
            return False
        return bool(names) and all((self.directory / name).is_file() for name in names)

    def install(self, archive: Path | None = None) -> bool:
        """
        Unpack *archive*, the site's zip, or else download every transcript the rollouts page
        lists; returns False when already installed. Raises :class:`GdpxInstallError`.
        """
        if self.is_installed():
            return False
        shutil.rmtree(self.directory, ignore_errors=True)
        self.directory.mkdir(parents=True)
        names = self._unpack(archive) if archive else self._download()
        if not names:
            raise GdpxInstallError(f"no GDPx transcripts found in {archive or ROLLOUTS_URL}")
        self.marker.write_text(json.dumps({"transcripts": names}, indent=2) + "\n", encoding="utf-8")
        return True

    def _unpack(self, archive: Path) -> list[str]:
        try:
            with zipfile.ZipFile(archive) as zipped:
                names = sorted(name for name in zipped.namelist() if TRANSCRIPT_NAME.fullmatch(name))
                for name in names:
                    target = self.directory / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zipped.open(name) as source, target.open("wb") as sink:
                        shutil.copyfileobj(source, sink)
        except (OSError, zipfile.BadZipFile) as exc:
            raise GdpxInstallError(f"could not unpack the GDPx transcripts from {archive}: {exc}") from exc
        return names

    def _download(self) -> list[str]:
        try:
            page = requests.get(ROLLOUTS_URL, timeout=DOWNLOAD_TIMEOUT)
            page.raise_for_status()
        except requests.RequestException as exc:
            raise GdpxInstallError(f"could not read {ROLLOUTS_URL}: {exc}") from exc
        links = transcript_links(page.text)
        for url, name in links:
            target = self.directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                response = requests.get(url, timeout=DOWNLOAD_TIMEOUT)
                response.raise_for_status()
            except requests.RequestException as exc:
                raise GdpxInstallError(f"could not download {name}: {exc}") from exc
            target.write_bytes(response.content)
        return [name for _, name in links]

    def transcripts(self) -> list[Transcript]:
        found = (Transcript.parse(self.directory, path) for path in self.directory.rglob("*.jsonl.gz"))
        return sorted((t for t in found if t), key=lambda t: (t.task, t.model, t.rollout, t.subagent or 0))


def select_transcripts(
    transcripts: Iterable[Transcript], tasks: Iterable[str] = (), models: Iterable[str] = ()
) -> list[Transcript]:
    """
    The transcripts of *tasks* by *models*, every one when either is empty. Raises ValueError
    naming any task or model with no transcripts.
    """
    transcripts = list(transcripts)
    tasks, models = set(tasks), set(models)
    for kind, wanted, known in (
        ("task", tasks, {t.task for t in transcripts}),
        ("model", models, {t.model for t in transcripts}),
    ):
        if unknown := sorted(wanted - known):
            raise ValueError(
                f"no GDPx transcripts for {kind} {', '.join(unknown)}; there are: {', '.join(sorted(known))}"
            )
    return [t for t in transcripts if (not tasks or t.task in tasks) and (not models or t.model in models)]


def _records(path: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        records = [json.loads(line) for line in lines if line.strip()]
    yield from sorted(records, key=lambda record: record.get("idx") or 0)


def _tokens(blocks: Iterable[Mapping[str, Any]] | None, kinds: frozenset[str] | None = None) -> float:
    """The estimated tokens in content *blocks* of *kinds* (every kind when None)."""
    chars = 0.0
    for block in blocks or ():
        kind = block.get("type")
        if kinds is not None and kind not in kinds:
            continue
        if kind == "image":
            chars += IMAGE_TOKENS * CHARS_PER_TOKEN
        elif kind == "tool_use":
            chars += len(block.get("name") or "") + len(block.get("arguments_json") or "")
        else:
            chars += len(block.get("text") or "")
    return chars / CHARS_PER_TOKEN


def _time(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


@dataclass
class _Context:
    """The context a session's next model call reads, as an estimated length and block hashes."""

    block_size: int
    tokens: float = 0.0
    hashes: list[int] = field(default_factory=list)
    next_hash: int = 0

    def blocks(self) -> list[int]:
        """The context's block hashes, a new hash for each block past the last call's."""
        needed = max(1, math.ceil(self.tokens / self.block_size))
        while len(self.hashes) < needed:
            self.hashes.append(self.next_hash)
            self.next_hash += 1
        return self.hashes[:needed]

    def compact(self, tokens: float) -> None:
        """Replace the context by a summary of *tokens*, sharing nothing with what came before."""
        self.tokens = tokens
        self.hashes = []


def weka_trace(transcript: Transcript, max_context: int, block_size: int = BLOCK_SIZE) -> dict[str, Any] | None:
    """
    *transcript*'s session as a Weka trace: one request per model call, cut before the first
    whose input and output exceed *max_context* tokens. None when fewer than
    :data:`MIN_REQUESTS` calls fit.
    """
    context = _Context(block_size)
    trace_requests: list[dict[str, Any]] = []
    models: list[str] = []
    session_id = transcript.name
    start: float | None = None
    previous_end: float | None = None
    for record in _records(transcript.path):
        kind = record.get("kind")
        if kind == "session_start":
            session_id = str(record.get("session_id") or session_id)
        elif kind == "config" and isinstance(record.get("system_prompt"), str):
            context.tokens += len(record["system_prompt"]) / CHARS_PER_TOKEN
        elif kind in _CONTEXT_KINDS:
            context.tokens += _tokens(record.get("content"))
        elif kind == "context_compaction":
            context.compact(float(record.get("tokens_after") or 0))
        elif kind == "model_call":
            hashes = context.blocks()
            usage_out = (record.get("usage") or {}).get("output_tokens")
            output = int(usage_out) if usage_out else max(1, round(_tokens(record.get("content"))))
            if len(hashes) * block_size + output > max_context:
                break
            requested, completed = _time(record.get("requested_at")), _time(record.get("completed_at"))
            first_token = _time(record.get("first_token_at"))
            previous = trace_requests[-1] if trace_requests else {"t": 0.0}
            if requested is None:
                t = previous["t"] + previous.get("api_time", 0.0)
            else:
                start = requested - previous["t"] if start is None else start
                t = max(previous["t"], requested - start)
            request: dict[str, Any] = {
                "t": round(t, 3),
                "type": "s" if first_token is not None and requested is not None else "n",
                "model": str(record.get("model") or transcript.model),
                "in": len(hashes) * block_size,
                "out": output,
                "hash_ids": hashes,
            }
            if requested is not None and completed is not None and completed >= requested:
                request["api_time"] = round(completed - requested, 3)
                if previous_end is not None:
                    request["think_time"] = round(max(0.0, requested - previous_end), 3)
            if request["type"] == "s":
                request["ttft"] = round(max(0.0, first_token - requested), 3)
            previous_end = completed
            trace_requests.append(request)
            if request["model"] not in models:
                models.append(request["model"])
            context.tokens += _tokens(record.get("content"), frozenset({"text", "tool_use"}))
    if len(trace_requests) < MIN_REQUESTS:
        return None
    return {
        "id": session_id,
        "models": models,
        "block_size": block_size,
        "hash_id_scope": "local",
        "requests": trace_requests,
    }


@dataclass
class ConversionSummary:
    """What :func:`write_weka_traces` wrote: traces and calls kept, and what did not fit."""

    directory: Path
    traces: int = 0
    requests: int = 0
    calls: int = 0
    truncated: int = 0
    skipped: list[str] = field(default_factory=list)

    @property
    def kept_ratio(self) -> float | None:
        return self.requests / self.calls if self.calls else None


def _model_calls(path: Path) -> int:
    return sum(record.get("kind") == "model_call" for record in _records(path))


def write_weka_traces(
    transcripts: Iterable[Transcript], directory: Path, max_context: int, block_size: int = BLOCK_SIZE
) -> ConversionSummary:
    """
    Write each transcript's :func:`weka_trace` to *directory*, emptied first, as
    ``<name>.json``, for ``aiperf --custom-dataset-type weka_trace --input-file`` *directory*.
    """
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    summary = ConversionSummary(directory)
    for transcript in transcripts:
        calls = _model_calls(transcript.path)
        summary.calls += calls
        trace = weka_trace(transcript, max_context, block_size)
        if trace is None:
            summary.skipped.append(transcript.name)
            continue
        kept = len(trace["requests"])
        summary.traces += 1
        summary.requests += kept
        summary.truncated += kept < calls
        (directory / f"{transcript.name}.json").write_text(json.dumps(trace), encoding="utf-8")
    return summary


class GdpxWorkload(AgentxWorkload):
    """
    The GDPx transcripts written by :func:`write_weka_traces`, replayed and scored as an AgentX
    run: *aiperf_options* name them as ``input_file`` with ``custom_dataset_type: weka_trace``.
    """

    workload_name = "GDPx"
