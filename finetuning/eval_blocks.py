"""Run ``coalition-travel-eval`` in resumable blocks and keep a manifest of what was run.

    python finetuning/eval_blocks.py run --dataset data/finetuning/v0.2.1/eval_validation.jsonl \\
        --model qwen2.5-7b-coalition-s0 --workdir finetuning/results/blocks_tuned_validation_v0.2.1_seed0
    python finetuning/eval_blocks.py status --workdir finetuning/results/blocks_tuned_validation_v0.2.1_seed0

Why blocks: the evaluator writes its result file only when ALL its examples are done, and 150 examples
take about two hours on this Mac (the previous full run lasted 20 h of wall-clock because the Mac went
to sleep). A block of 15 bounds what an interruption can lose. The evaluator is not modified and each
request is the one a single run would send (same prompt, same options, one stateless call per example).

The manifest records the SHA-256 of the dataset, of every block file and of the protocol, the model
digest and the Ollama version. Re-running the same command resumes: finished blocks are skipped, and
nothing is accepted unless the evaluator's own metadata matches (model, digest, ids, status).

A transport error or a timeout (``LLMProviderError``) comes from the machine, not the model: that example
is replayed once, alone, and the replay replaces it (EVALUATION_PROTOCOL.md, X3). A structured-output
error is final. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROTOCOL = HERE / "results" / "EVALUATION_PROTOCOL.md"
EVALUATOR = ROOT / ".venv" / "bin" / "coalition-travel-eval"
LOW_BATTERY_PERCENT = (
    25  # a 15-example block drains about 15 points unplugged: start only above this
)
TRANSPORT_ERROR = "LLMProviderError"
EXIT_SETUP, EXIT_INVALID, EXIT_BATTERY = 2, 3, 4


def terminate(signum, frame):
    """SIGTERM stops the run like Ctrl-C: the evaluator child is ended, the manifest stays valid."""
    raise KeyboardInterrupt


class Stop(Exception):
    """A reason to stop that the person must see; ``code`` is the exit status."""

    def __init__(self, message: str, code: int = EXIT_SETUP):
        super().__init__(message)
        self.code = code


def shown(path: Path) -> str:
    """A path relative to the repository when it is inside it (manifests are shared)."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def log(workdir: Path, message: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with (workdir / "progress.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def battery() -> tuple[bool | None, int | None]:
    """(on AC power, charge percent) from ``pmset``; (None, None) when it is not available."""
    try:
        text = subprocess.run(
            ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    percent = re.search(r"(\d+)%", text)
    return "AC Power" in text, int(percent.group(1)) if percent else None


def served(host: str, model: str) -> dict:
    """Digest and server version of ``model`` as this Ollama serves it."""
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=30) as response:
            tags = json.loads(response.read())["models"]
        with urllib.request.urlopen(host.rstrip("/") + "/api/version", timeout=30) as response:
            version = json.loads(response.read())["version"]
    except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
        raise Stop(f"cannot query Ollama at {host}: {exc}") from exc
    entry = next((m for m in tags if m["name"] in (model, f"{model}:latest")), None)
    if entry is None:
        raise Stop(f"Ollama does not serve {model!r}")
    return {"digest": entry["digest"], "ollama_version": version}


def read_records(dataset: Path) -> list[tuple[str, str]]:
    records = []
    for line in dataset.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append((json.loads(line)["id"], line))
    if not records:
        raise Stop(f"{dataset} has no records")
    return records


def plan(records: list[tuple[str, str]], size: int) -> list[dict]:
    return [
        {"index": number, "ids": [i for i, _ in records[start : start + size]], "status": "pending"}
        for number, start in enumerate(range(0, len(records), size))
    ]


def load_or_create(args: argparse.Namespace, records: list[tuple[str, str]]) -> dict:
    path = args.workdir / "manifest.json"
    dataset_sha = sha256_of(args.dataset)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        same = (
            manifest["dataset"]["sha256"] == dataset_sha
            and manifest["model"] == args.model
            and manifest["chunk_size"] == args.chunk_size
            and manifest["options"] == options(args)
            and manifest["protocol"]["sha256"] == sha256_of(args.protocol)
        )
        if not same:
            raise Stop(f"{path} was made for another dataset, model, options or protocol")
        return manifest
    if not args.protocol.is_file():
        raise Stop(f"no protocol at {args.protocol}: the protocol is written before the run")
    info = served(args.host, args.model)
    manifest = {
        "schema": 1,
        "created_at_utc": now(),
        "dataset": {"path": shown(args.dataset), "sha256": dataset_sha, "records": len(records)},
        "model": args.model,
        "model_digest": info["digest"],
        "ollama_version": info["ollama_version"],
        "protocol": {"path": shown(args.protocol), "sha256": sha256_of(args.protocol)},
        "options": options(args),
        "chunk_size": args.chunk_size,
        "evaluator": shown(args.evaluator),
        "blocks": plan(records, args.chunk_size),
        "retries": {},
    }
    for sub in ("chunks", "out"):
        (args.workdir / sub).mkdir(parents=True, exist_ok=True)
    by_id = dict(records)
    for block in manifest["blocks"]:
        name = f"block-{block['index']:02d}"
        block_file = args.workdir / "chunks" / f"{name}.jsonl"
        block_file.write_text("\n".join(by_id[i] for i in block["ids"]) + "\n", encoding="utf-8")
        block["file"] = f"chunks/{name}.jsonl"
        block["file_sha256"] = sha256_of(block_file)
        block["output"] = f"out/{name}.json"
    save(path, manifest)
    return manifest


def options(args: argparse.Namespace) -> dict:
    return {"timeout": args.timeout, "temperature": 0.0, "seed": args.seed}


def evaluate(args: argparse.Namespace, manifest: dict, dataset: Path, output: Path) -> None:
    """One evaluator process; the exit status is not trusted, the output file is checked."""
    command = [
        str(args.evaluator),
        "--dataset", str(dataset),
        "--model", args.model,
        "--model-digest", manifest["model_digest"],
        "--timeout", str(args.timeout),
        "--temperature", "0",
        "--seed", str(args.seed),
        "--output", str(output),
    ]  # fmt: skip
    errors = output.with_suffix(".stderr.log")
    with errors.open("w", encoding="utf-8") as stderr:
        child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=stderr, cwd=ROOT)
        try:
            child.wait()
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=30)


def problems_of(output: Path, ids: list[str], manifest: dict) -> list[str]:
    if not output.is_file():
        return ["the evaluator wrote no result file"]
    try:
        result = json.loads(output.read_text(encoding="utf-8"))
        configuration = result["run"]["configuration"]
        found = [example["id"] for example in result["examples"]]
    except (ValueError, KeyError, TypeError):
        return ["the result file is not an evaluator result"]
    problems = []
    if result["run"].get("status") != "completed":
        problems.append(f"run status is {result['run'].get('status')!r}")
    if found != ids:
        problems.append("the examples are not the block's ids, in order")
    if configuration.get("model") != manifest["model"]:
        problems.append("the evaluator ran another model")
    if configuration.get("model_digest") != manifest["model_digest"]:
        problems.append("the evaluator recorded another model digest")
    if configuration.get("timeout_seconds") != manifest["options"]["timeout"]:
        problems.append("the evaluator used another timeout")
    expected = {"temperature": 0.0, "stream": False, "seed": manifest["options"]["seed"]}
    if configuration.get("inference_parameters") != expected:
        problems.append("the evaluator used other inference parameters")
    return problems


def run_block(args, manifest, block, by_id) -> list[dict]:
    started = time.monotonic()
    output = args.workdir / block["output"]
    block_file = args.workdir / block["file"]
    if sha256_of(block_file) != block["file_sha256"]:
        raise Stop(f"{block['file']} changed since the manifest was written", EXIT_INVALID)
    evaluate(args, manifest, block_file, output)
    problems = problems_of(output, block["ids"], manifest)
    if problems:
        raise Stop(f"block {block['index']}: " + "; ".join(problems), EXIT_INVALID)
    errors = json.loads(output.read_text(encoding="utf-8"))["errors"]
    for error in errors:
        if error["error"] == TRANSPORT_ERROR and error["id"] not in manifest["retries"]:
            retry(args, manifest, error["id"], by_id)
    block.update(status="done", finished_at_utc=now(), seconds=round(time.monotonic() - started))
    block["errors"] = errors
    save(args.workdir / "manifest.json", manifest)
    return errors


def retry(args, manifest, example_id: str, by_id: dict[str, str]) -> None:
    single = args.workdir / "chunks" / f"retry-{example_id}.jsonl"
    single.write_text(by_id[example_id] + "\n", encoding="utf-8")
    output = args.workdir / "out" / f"retry-{example_id}.json"
    evaluate(args, manifest, single, output)
    problems = problems_of(output, [example_id], manifest)
    if problems:
        raise Stop(f"retry of {example_id}: " + "; ".join(problems), EXIT_INVALID)
    manifest["retries"][example_id] = {"output": f"out/retry-{example_id}.json", "at": now()}
    save(args.workdir / "manifest.json", manifest)
    log(args.workdir, f"  {example_id}: transport error replayed once")


def run(args: argparse.Namespace) -> int:
    records = read_records(args.dataset)
    by_id = dict(records)
    args.workdir.mkdir(parents=True, exist_ok=True)
    manifest = load_or_create(args, records)
    if args.freeze_check:
        checked = subprocess.run(
            [sys.executable, str(HERE / "freeze_model.py"), "check", "--require-ollama"],
            check=False,
        )
        if checked.returncode:
            raise Stop("the model served is not the frozen one", EXIT_INVALID)
    wanted = {int(i) for i in args.only.split(",")} if args.only else None
    todo = [
        b
        for b in manifest["blocks"]
        if b["status"] != "done" and (wanted is None or b["index"] in wanted)
    ]
    total = len(manifest["blocks"])
    log(args.workdir, f"{args.model}: {len(todo)} block(s) to run out of {total}")
    for block in todo:
        if served(args.host, args.model)["digest"] != manifest["model_digest"]:
            raise Stop("the digest Ollama serves is not the one in the manifest", EXIT_INVALID)
        on_ac, percent = battery()
        if on_ac is False and percent is not None and percent < LOW_BATTERY_PERCENT:
            raise Stop(
                f"battery at {percent}% and not charging: plug in, then run again", EXIT_BATTERY
            )
        power = "?" if on_ac is None else ("secteur" if on_ac else f"batterie {percent}%")
        log(
            args.workdir,
            f"block {block['index'] + 1}/{total} ({block['ids'][0]}..{block['ids'][-1]}), {power}",
        )
        errors = run_block(args, manifest, block, by_id)
        log(
            args.workdir, f"  done in {block['seconds'] / 60:.1f} min, {len(errors)} failed call(s)"
        )
    return 0


def status(args: argparse.Namespace) -> int:
    manifest = json.loads((args.workdir / "manifest.json").read_text(encoding="utf-8"))
    print(
        f"{manifest['model']} ({manifest['model_digest'][:12]}), Ollama {manifest['ollama_version']}"
    )
    for block in manifest["blocks"]:
        errors = block.get("errors")
        failed = "" if errors is None else f", {len(errors)} failed call(s)"
        print(
            f"  block {block['index']:02d} {block['ids'][0]}..{block['ids'][-1]}: {block['status']}{failed}"
        )
    done = sum(b["status"] == "done" for b in manifest["blocks"])
    print(
        f"{done}/{len(manifest['blocks'])} blocks done; {len(manifest['retries'])} replayed example(s)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--dataset", type=Path, required=True)
    runner.add_argument("--model", required=True)
    runner.add_argument("--chunk-size", type=int, default=15)
    runner.add_argument("--only", help="comma-separated block indexes (0-based), e.g. 1 or 0,1")
    runner.add_argument("--timeout", type=float, default=300.0)
    runner.add_argument("--seed", type=int, default=0)
    runner.add_argument("--protocol", type=Path, default=PROTOCOL)
    runner.add_argument("--evaluator", type=Path, default=EVALUATOR)
    runner.add_argument("--host", default="http://localhost:11434")
    runner.add_argument(
        "--freeze-check", action="store_true", help="refuse unless the model is the frozen one"
    )
    state = sub.add_parser("status")
    for step in (runner, state):
        step.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run" and shutil.which(str(args.evaluator)) is None:
        parser.error(f"evaluator not found or not executable: {args.evaluator}")
    args.workdir = args.workdir.resolve()
    if args.command == "run":
        args.dataset, args.protocol = args.dataset.resolve(), args.protocol.resolve()
        args.evaluator = args.evaluator.absolute()
    signal.signal(signal.SIGTERM, terminate)
    try:
        return run(args) if args.command == "run" else status(args)
    except Stop as stop:
        print(f"STOP: {stop}", file=sys.stderr)
        return stop.code
    except KeyboardInterrupt:
        print("interrupted: run the same command again to resume", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
