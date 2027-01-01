# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
MLPerf LoadGen system under test (SUT) for an OpenAI-compatible server: each sample LoadGen
issues is sent to the server, and the generated token ids go back to LoadGen.

With --token-column, a sample goes to /v1/completions as the dataset's token ids, as the
benchmark's reference model expects them. With --chat-messages, it goes to /v1/chat/completions
as the benchmark's prompt in messages, for the server to apply the served model's own template.

Runs in the MLPerf harness venv (mlcommons-loadgen, aiohttp, pandas), not the test's own.
Offline sends every sample at once, at most --max-concurrency in flight; Server and SingleStream
stream each response and report its first token to LoadGen, for TTFT and TPOT.

Each sample's times, in seconds from the SUT's start, go to sample_times.json: when LoadGen
issued it, when it was sent, its first token (streamed scenarios only) and when it finished.

An accuracy dataset can ask a question several times. Where it has the prompts' text, the question of
each sample, as a number the repeats share, goes to sample_questions.json.

With --answers-log, each sample's token ids go to that file as it finishes, one JSON object a line, for
mlperf_retry_openai.py to grade while the run goes on.
"""

import argparse
import array
import asyncio
import json
import re
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import IO

import aiohttp
import mlperf_loadgen as lg
import numpy as np
import pandas as pd

SCENARIOS = {
    "Offline": lg.TestScenario.Offline,
    "Server": lg.TestScenario.Server,
    "SingleStream": lg.TestScenario.SingleStream,
}

#: gpt-oss-120b's system instructions, from inside its Harmony-formatted prompt.
DEVELOPER = re.compile(r"<\|start\|>developer<\|message\|># Instructions\s*(.*?)<\|end\|>", re.S)


def llama3_1_8b_messages(row) -> list[dict]:
    return [{"role": "user", "content": row["instruction"]["llama"].format(input=row["input"])}]


def llama2_70b_messages(row) -> list[dict]:
    system = [{"role": "system", "content": row["system_prompt"]}] if row["system_prompt"] else []
    return [*system, {"role": "user", "content": row["question"]}]


def deepseek_r1_messages(row) -> list[dict]:
    return [{"role": "user", "content": row["text_input"]}]


def gpt_oss_120b_messages(row) -> list[dict]:
    if "original_messages" in row:
        return [{"role": message["role"], "content": message["content"]} for message in row["original_messages"]]
    developer = DEVELOPER.search(row["text_input"])
    system = [{"role": "system", "content": developer.group(1).strip()}] if developer else []
    return [*system, {"role": "user", "content": row["prompt"]}]


#: Each benchmark's prompt as chat messages, for a model other than its reference one.
CHAT_MESSAGES = {
    "llama3.1-8b": llama3_1_8b_messages,
    "llama2-70b": llama2_70b_messages,
    "deepseek-r1": deepseek_r1_messages,
    "gpt-oss-120b": gpt_oss_120b_messages,
}

#: The letter of a multiple choice option, such as "(A) ", which a repeat may give to another option.
OPTION_LETTER = re.compile(r"^\s*\(?[A-Z][).:]\s*")

#: Kept in sut_stats.json, for the test to report why requests failed.
MAX_RECORDED_ERRORS = 10

#: The fields of each row of sample_times.json.
SAMPLE_TIME_COLUMNS = ["index", "issued", "sent", "first_token", "finished", "tokens", "failed"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="Offline")
    parser.add_argument("--mode", choices=["performance", "accuracy"], default="performance")
    parser.add_argument("--api-server", required=True, help="base URL, e.g. http://localhost:8080")
    parser.add_argument("--model", required=True, help="the model name the server serves")
    parser.add_argument("--dataset-path", required=True, help="the benchmark's dataset: JSON, pickle or parquet")
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--token-column", help="send this column's token ids to /v1/completions")
    prompts.add_argument("--chat-messages", choices=sorted(CHAT_MESSAGES), help="send this benchmark's prompts as chat")
    parser.add_argument("--generation", required=True, help="the generation settings, as a JSON object")
    parser.add_argument("--lg-model-name", required=True, help="the benchmark's name in mlperf.conf")
    parser.add_argument("--user-conf", required=True)
    parser.add_argument("--output-log-dir", required=True)
    parser.add_argument("--max-concurrency", type=int, default=256, help="requests in flight at most")
    parser.add_argument(
        "--request-timeout", type=float, default=3600.0, help="seconds per request, queueing in the server included"
    )
    parser.add_argument("--answers-log", help="write each answer here as it finishes, one JSON object a line")
    return parser.parse_args()


def output_token_ids(choice: dict) -> list[int]:
    """
    The token ids in one completion choice: vLLM's ``token_ids`` where it returns them, else the
    ``token_id:N`` strings ``return_tokens_as_token_ids`` puts in its logprobs.
    """
    if choice.get("token_ids") is not None:
        return list(choice["token_ids"])
    tokens = (choice.get("logprobs") or {}).get("tokens") or []
    return [int(token.rpartition("token_id:")[2]) for token in tokens]


class OpenAiSut:
    """Sends LoadGen's samples to *url* from an event loop of its own, *max_concurrency* at a time."""

    def __init__(self, args: argparse.Namespace, prompts: list):
        self.chat = args.chat_messages is not None
        self.url = args.api_server.rstrip("/") + ("/v1/chat/completions" if self.chat else "/v1/completions")
        self.model = args.model
        self.prompts = prompts
        self.generation = json.loads(args.generation)
        self.stream = args.scenario != "Offline"
        self.timeout = aiohttp.ClientTimeout(total=args.request_timeout)
        self.max_concurrency = args.max_concurrency
        self.stats = {"requests": 0, "errors": 0, "output_tokens": 0, "error_messages": []}
        self.sample_times: list[list] = []
        self.answers_log: IO[str] | None = None
        self.started = time.monotonic()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="sut-loop", daemon=True)
        self.session: aiohttp.ClientSession | None = None
        self.slots: asyncio.Semaphore | None = None

    def start(self) -> None:
        self.started = time.monotonic()
        self.thread.start()
        asyncio.run_coroutine_threadsafe(self._open(), self.loop).result()

    async def _open(self) -> None:
        self.slots = asyncio.Semaphore(self.max_concurrency)
        # Idle connections close after 4 s, before vLLM's 5 s keep-alive (VLLM_HTTP_TIMEOUT_KEEP_ALIVE)
        # does: aiohttp's 15 s default reuses ones the server has just closed, and the request fails.
        connector = aiohttp.TCPConnector(limit=self.max_concurrency, keepalive_timeout=4)
        self.session = aiohttp.ClientSession(timeout=self.timeout, connector=connector)

    def stop(self) -> None:
        asyncio.run_coroutine_threadsafe(self.session.close(), self.loop).result()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()

    def issue_queries(self, samples) -> None:
        issued = self._now()
        for sample in samples:
            asyncio.run_coroutine_threadsafe(self._query(sample.id, sample.index, issued), self.loop)

    def flush_queries(self) -> None:
        pass

    def _payload(self, index: int) -> dict:
        if self.chat:
            prompt = {"messages": self.prompts[index]}
        else:
            prompt = {"prompt": self.prompts[index], "logprobs": 0, "return_tokens_as_token_ids": True}
        return {"model": self.model, **prompt, **self.generation, "stream": self.stream, "return_token_ids": True}

    def _now(self) -> float:
        return round(time.monotonic() - self.started, 3)

    async def _query(self, sample_id: int, index: int, issued: float) -> None:
        tokens: list[int] = []
        first_reported = False
        first_token = None
        failed = False
        async with self.slots:
            self.stats["requests"] += 1
            sent = self._now()
            try:
                async with self.session.post(self.url, json=self._payload(index)) as response:
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:300]}")
                    if not self.stream:
                        tokens = output_token_ids((await response.json())["choices"][0])
                    else:
                        async for line in response.content:
                            text = line.decode().strip()
                            if not text.startswith("data:") or text == "data: [DONE]":
                                continue
                            choices = json.loads(text[5:]).get("choices") or []
                            tokens += output_token_ids(choices[0]) if choices else []
                            if tokens and not first_reported:
                                first_token = self._now()
                                respond(lg.FirstTokenComplete, sample_id, tokens[:1])
                                first_reported = True
                if not tokens:
                    raise RuntimeError("the server returned no token ids")
            except Exception as exc:  # noqa: BLE001 -- every failure is counted, and LoadGen still needs an answer
                failed = True
                self.stats["errors"] += 1
                if len(self.stats["error_messages"]) < MAX_RECORDED_ERRORS:
                    self.stats["error_messages"].append(f"sample {index}: {type(exc).__name__}: {exc}")
        if self.stream and not first_reported:
            respond(lg.FirstTokenComplete, sample_id, tokens[:1])
        self.stats["output_tokens"] += len(tokens)
        self.sample_times.append([index, issued, sent, first_token, self._now(), len(tokens), failed])
        if self.answers_log is not None:
            self.answers_log.write(json.dumps({"sample": index, "tokens": tokens}) + "\n")
            self.answers_log.flush()
        respond(lg.QuerySamplesComplete, sample_id, tokens, n_tokens=len(tokens))


def respond(callback, sample_id: int, tokens: list[int], n_tokens: int | None = None) -> None:
    """Hand *tokens* to LoadGen through *callback*, as int32 like the reference SUT."""
    data = array.array("B", np.array(tokens, np.int32).tobytes())
    address, size = data.buffer_info()
    args = (sample_id, address, size) + (() if n_tokens is None else (n_tokens,))
    callback([lg.QuerySampleResponse(*args)])


def read_dataset(path: str) -> pd.DataFrame:
    """The benchmark's dataset, from MLCommons' JSON, pickle (gzipped or not) or parquet."""
    if path.endswith(".json"):
        return pd.read_json(path)
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_pickle(path)


def question_text(prompt: str) -> str:
    """*prompt* as every repeat of its question has it: its lines sorted, without option letters."""
    return "\n".join(sorted(OPTION_LETTER.sub("", line).strip() for line in prompt.splitlines()))


def question_ids(datasets: Iterable[str], prompts: Iterable[str]) -> list[int]:
    """Each sample's question, numbered as first met; samples of one dataset asking the same share it."""
    numbers: dict[tuple[str, str], int] = {}
    return [
        numbers.setdefault((dataset, question_text(prompt)), len(numbers))
        for dataset, prompt in zip(datasets, prompts, strict=True)
    ]


def write_questions(args: argparse.Namespace, path: Path) -> None:
    """Write :func:`question_ids` of an accuracy run's dataset to *path*, where it has the prompts' text."""
    if args.mode != "accuracy":
        return
    dataset = read_dataset(args.dataset_path)
    if {"dataset", "text_input"} <= set(dataset.columns):
        path.write_text(json.dumps(question_ids(dataset["dataset"], dataset["text_input"])) + "\n", encoding="utf-8")


def read_prompts(args: argparse.Namespace) -> list:
    dataset = read_dataset(args.dataset_path).reset_index(drop=True)
    if args.chat_messages:
        messages = CHAT_MESSAGES[args.chat_messages]
        return [messages(row) for _, row in dataset.iterrows()]
    return [[int(token) for token in tokens] for tokens in dataset[args.token_column]]


def main() -> None:
    args = parse_args()
    prompts = read_prompts(args)
    total = len(prompts)

    settings = lg.TestSettings()
    settings.scenario = SCENARIOS[args.scenario]
    settings.FromConfig(args.user_conf, args.lg_model_name, args.scenario)
    settings.mode = lg.TestMode.AccuracyOnly if args.mode == "accuracy" else lg.TestMode.PerformanceOnly

    output = Path(args.output_log_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_questions(args, output / "sample_questions.json")
    log_settings = lg.LogSettings()
    log_settings.log_output.outdir = str(output)
    log_settings.log_output.copy_summary_to_stdout = True
    log_settings.enable_trace = False

    sut = OpenAiSut(args, prompts)
    sut.stats["samples"] = total
    if args.answers_log:
        sut.answers_log = open(args.answers_log, "w", encoding="utf-8")  # noqa: SIM115 -- open for the whole run
    sut.start()
    qsl = lg.ConstructQSL(total, total, lambda _: None, lambda _: None)
    lg_sut = lg.ConstructSUT(sut.issue_queries, sut.flush_queries)
    try:
        lg.StartTestWithLogSettings(lg_sut, qsl, settings, log_settings)
    finally:
        sut.stop()
        lg.DestroySUT(lg_sut)
        lg.DestroyQSL(qsl)
        (output / "sut_stats.json").write_text(json.dumps(sut.stats, indent=2) + "\n", encoding="utf-8")
        times = {"columns": SAMPLE_TIME_COLUMNS, "rows": sut.sample_times}
        (output / "sample_times.json").write_text(json.dumps(times) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
