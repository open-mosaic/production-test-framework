# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
Ask the questions a graded MLPerf accuracy run got wrong again, until each is answered correctly or
has used its retries.

The repeats LoadGen sent are a question's first tries. A question none of them answered is asked one
try at a time, taking its repeats' prompts in turn, and each answer is graded by the reference's own
graders before the next. Questions are retried side by side, at most --max-concurrency.

With --follow, it runs beside the accuracy run instead of after it: it grades the answers
mlperf_sut_openai.py writes to that file as they finish, and asks a question again as soon as all of
its repeats are wrong. Its requests come on top of the accuracy run's own.

--boxed-choices is for models other than the reference one, whose multiple choice answers the
reference reads wrong: the last \\boxed{letter} of an answer is its choice, in the accuracy run's
answers too.

Runs in the MLPerf harness venv, beside mlperf_sut_openai.py, and writes retries.json.
"""

import argparse
import array
import asyncio
import json
import os
import re
import sys
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import aiohttp
from mlperf_sut_openai import OpenAiSut, output_token_ids, question_ids, read_dataset, read_prompts

#: The fields of each row of retries.json's tries.
TRY_COLUMNS = ["sample", "question", "issued", "finished", "tokens", "correct", "failed"]

BOXED_CHOICE = re.compile(r"\\boxed\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{\s*)?\(?([A-J])\)?\s*\}")

#: Seconds a program may take to be graded, as in the reference.
CODE_TIMEOUT = 80.0
CODE_WORKERS = 32

#: Seconds between looks for new answers of a run still going on.
FOLLOW_INTERVAL = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-path", required=True)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--token-column")
    prompts.add_argument("--chat-messages")
    parser.add_argument("--generation", required=True)
    parser.add_argument("--run-dir", required=True, help="the accuracy run's directory, where retries.json goes")
    parser.add_argument("--reference-dir", required=True, help="the benchmark's reference, with eval_accuracy.py")
    parser.add_argument("--max-retries", type=int, required=True)
    parser.add_argument("--time-limit", type=float, required=True, help="seconds after which no question is asked")
    parser.add_argument("--boxed-choices", action="store_true")
    parser.add_argument("--follow", help="the accuracy run's --answers-log, to retry while that run goes on")
    parser.add_argument("--max-concurrency", type=int, default=256)
    parser.add_argument("--request-timeout", type=float, default=3600.0)
    return parser.parse_args()


def boxed_choice(text: str) -> str | None:
    """The letter in *text*'s last ``\\boxed{}`` that holds one, or None."""
    found = BOXED_CHOICE.findall(text)
    return found[-1] if found else None


def is_choice(dataset: str) -> bool:
    return "gpqa" in dataset.lower()


def unsolved_questions(answers: list[dict], questions: list[int]) -> dict[int, list[int]]:
    """The samples asked of each question that none of *answers* got right."""
    samples: dict[int, list[int]] = {}
    solved = set()
    for answer in sorted(answers, key=lambda answer: answer["qsl_idx"]):
        question = questions[answer["qsl_idx"]]
        samples.setdefault(question, []).append(answer["qsl_idx"])
        if answer["is_correct"]:
            solved.add(question)
    return {question: asked for question, asked in samples.items() if question not in solved}


def regraded_choices(answers: list[dict], log: list[dict], truths: list, decode: Callable) -> dict[int, bool]:
    """Whether each multiple choice answer's boxed letter is right, for those that box one."""
    choices = {answer["qsl_idx"] for answer in answers if is_choice(answer["dataset"])}
    grades = {}
    for entry in log:
        sample = entry["qsl_idx"]
        if sample in choices and (choice := boxed_choice(decode(list(array.array("i", bytes.fromhex(entry["data"])))))):
            grades[sample] = choice == str(truths[sample]).strip().upper()
    return grades


class Grader:
    """Grades one answer at a time with the reference's graders, programs in processes of their own."""

    def __init__(self, datasets: list[str], truths: list, boxed_choices: bool, code: bool):
        import eval_accuracy

        self.reference = eval_accuracy
        self.datasets = datasets
        self.truths = truths
        self.boxed_choices = boxed_choices
        self.pool = None
        self.code_slots = asyncio.Semaphore(CODE_WORKERS)
        if code:
            eval_accuracy.load_lcb_benchmark()
            self.pool = ProcessPoolExecutor(max_workers=CODE_WORKERS)

    async def correct(self, sample: int, text: str) -> bool:
        dataset, truth = self.datasets[sample], self.truths[sample]
        if self.boxed_choices and is_choice(dataset) and (choice := boxed_choice(text)):
            return choice == str(truth).strip().upper()
        evaluator = self.reference.get_evaluator(dataset)
        answer = evaluator["parse"](text)
        if answer is None:
            return False
        if "livecodebench" not in dataset.lower():
            return bool(evaluator["evaluate"](answer, truth))
        async with self.code_slots:
            grading = asyncio.get_running_loop().run_in_executor(
                self.pool, self.reference.evaluate_livecodebench_worker, (answer, truth)
            )
            try:
                return bool((await asyncio.wait_for(grading, CODE_TIMEOUT))[1])
            except Exception:  # noqa: BLE001 -- the reference counts a program it cannot grade as wrong
                return False

    def close(self) -> None:
        """End the graders, a program that never returns included."""
        if self.pool is not None:
            for process in list(self.pool._processes.values()):
                process.kill()
            self.pool.shutdown(wait=False, cancel_futures=True)


async def solve(
    question: int, samples: list[int], retries: int, ask: Callable, correct: Callable, tries: list[list]
) -> None:
    """Ask *question* up to *retries* times until an answer is correct, adding each try to *tries*."""
    for number in range(retries):
        sample = samples[number % len(samples)]
        issued = time.monotonic()
        try:
            tokens, text = await ask(sample)
            failed = False
        except Exception as exc:  # noqa: BLE001 -- a failed request is a try without an answer
            print(f"retry of sample {sample} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            tokens, text, failed = 0, "", True
        finished = time.monotonic()
        right = not failed and await correct(sample, text)
        tries.append([sample, question, issued, finished, tokens, right, failed])
        if right:
            return


async def finished_answers(path: Path, count: int) -> AsyncIterator[tuple[int, list[int]]]:
    """Each sample and its token ids in the answers log at *path*, as it is written, until *count* are read."""
    while not path.exists():
        await asyncio.sleep(FOLLOW_INTERVAL)
    with path.open(encoding="utf-8") as log:
        line = ""
        while count:
            line += log.readline()
            if not line.endswith("\n"):
                await asyncio.sleep(FOLLOW_INTERVAL)
                continue
            answer = json.loads(line)
            yield answer["sample"], answer["tokens"]
            line = ""
            count -= 1


async def follow(path: Path, questions: list[int], correct: Callable, retry: Callable, grades: dict[int, bool]) -> None:
    """
    Grade the answers in the log at *path* into *grades* as they come, and *retry* a question once all of
    its samples, by their place in *questions*, are answered wrong.
    """
    samples: dict[int, list[int]] = {}
    for sample, question in enumerate(questions):
        samples.setdefault(question, []).append(sample)

    async def grade(sample: int, tokens: list[int]) -> None:
        grades[sample] = bool(tokens) and await correct(sample, tokens)
        asked = samples[questions[sample]]
        if all(grades.get(other) is False for other in asked):
            await retry(questions[sample], asked)

    async with asyncio.TaskGroup() as group:
        async for sample, tokens in finished_answers(path, len(questions)):
            group.create_task(grade(sample, tokens))


async def retry_all(
    sut: OpenAiSut, work: Callable[[Callable], list[Coroutine]], args, decode: Callable, seconds: float
) -> bool:
    """
    Run side by side what *work* returns, given the function that asks a sample again; True when
    *seconds* ran out first.
    """
    slots = asyncio.Semaphore(args.max_concurrency)
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    connector = aiohttp.TCPConnector(limit=args.max_concurrency, keepalive_timeout=4)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:

        async def ask(sample: int) -> tuple[int, str]:
            async with slots, session.post(sut.url, json=sut._payload(sample)) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:300]}")
                tokens = output_token_ids((await response.json())["choices"][0])
            if not tokens:
                raise RuntimeError("the server returned no token ids")
            return len(tokens), decode(tokens)

        tasks = [asyncio.create_task(job) for job in work(ask)]
        if not tasks:
            return False
        done, pending = await asyncio.wait(tasks, timeout=max(0.0, seconds))
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            task.result()
        return bool(pending)


def main() -> None:
    launched = time.monotonic()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parse_args()
    args.scenario = "Offline"
    run_dir = Path(args.run_dir)
    os.chdir(args.reference_dir)
    sys.path.insert(0, args.reference_dir)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dataset = read_dataset(args.dataset_path).reset_index(drop=True)
    datasets, truths = list(dataset["dataset"]), list(dataset["ground_truth"])
    tries: list[list] = []
    regraded: dict[int, bool] = {}

    def decode(tokens: list[int]) -> str:
        return tokenizer.decode(tokens, skip_special_tokens=False)

    if args.follow:
        questions = question_ids(datasets, dataset["text_input"])
        to_grade = datasets
    else:
        answers = json.loads((run_dir / "accuracy.json").read_text(encoding="utf-8"))["detailed_results"]
        questions = json.loads((run_dir / "sample_questions.json").read_text(encoding="utf-8"))
        if args.boxed_choices:
            log = json.loads((run_dir / "mlperf_log_accuracy.json").read_text(encoding="utf-8"))
            regraded = regraded_choices(answers, log, truths, decode)
            answers = [
                {**answer, "is_correct": regraded.get(answer["qsl_idx"], answer["is_correct"])} for answer in answers
            ]
        unsolved = unsolved_questions(answers, questions)
        to_grade = [datasets[asked[0]] for asked in unsolved.values()]
    grader = Grader(datasets, truths, args.boxed_choices, any("livecodebench" in name.lower() for name in to_grade))
    sut = OpenAiSut(args, read_prompts(args))

    def work(ask: Callable) -> list[Coroutine]:
        def retry(question: int, asked: list[int]) -> Coroutine:
            return solve(question, asked, args.max_retries - len(asked) + 1, ask, grader.correct, tries)

        async def correct(sample: int, tokens: list[int]) -> bool:
            return await grader.correct(sample, decode(tokens))

        if args.follow:
            return [follow(Path(args.follow), questions, correct, retry, regraded)]
        return [retry(question, asked) for question, asked in unsolved.items()]

    started = time.monotonic()
    out_of_time = False
    try:
        left = args.time_limit - (started - launched)
        out_of_time = asyncio.run(retry_all(sut, work, args, decode, left))
    finally:
        result = {
            "started": started,
            "ended": time.monotonic(),
            "out_of_time": out_of_time,
            "regraded": regraded,
            "columns": TRY_COLUMNS,
            "tries": tries,
        }
        (run_dir / "retries.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
        grader.close()


if __name__ == "__main__":
    main()
