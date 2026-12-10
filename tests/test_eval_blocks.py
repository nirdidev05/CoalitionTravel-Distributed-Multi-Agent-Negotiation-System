"""finetuning/eval_blocks.py: blocks, resumption, replay of transport errors, refusals.

The evaluator is replaced by a stub that honours the real contract (flags in, result file out), so no
model is called; Ollama and the battery are stubbed too.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

FINETUNING = Path(__file__).resolve().parents[1] / "finetuning"
pytestmark = pytest.mark.skipif(
    not (FINETUNING / "eval_blocks.py").is_file(),
    reason="the finetuning kit is not in this checkout",
)

STUB = """#!{python}
import json, os, sys

options = dict(zip(sys.argv[1::2], sys.argv[2::2]))
dataset, output = options["--dataset"], options["--output"]
ids = [json.loads(line)["id"] for line in open(dataset) if line.strip()]
log = os.environ["STUB_LOG"]
open(log, "a").write(os.path.basename(dataset) + "\\n")
transport = os.environ.get("STUB_TRANSPORT", "").split(",")
schema = os.environ.get("STUB_SCHEMA", "").split(",")
replay = os.path.basename(dataset).startswith("retry-")
errors = [{{"id": i, "error": "StructuredOutputError"}} for i in ids if i in schema]
errors += [{{"id": i, "error": "LLMProviderError"}} for i in ids if i in transport and not replay]
result = {{
    "samples": len(ids),
    "errors": errors,
    "examples": [{{"id": i}} for i in ids],
    "run": {{
        "status": "completed",
        "configuration": {{
            "model": os.environ.get("STUB_MODEL", options["--model"]),
            "model_digest": options["--model-digest"],
            "timeout_seconds": float(options["--timeout"]),
            "inference_parameters": {{"temperature": 0.0, "stream": False, "seed": int(options["--seed"])}},
        }},
    }},
}}
open(output, "w").write(json.dumps(result))
sys.exit(1 if errors else 0)
"""


@pytest.fixture
def blocks(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("eval_blocks", FINETUNING / "eval_blocks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module, "served", lambda host, model: {"digest": "d1", "ollama_version": "t"}
    )
    monkeypatch.setattr(module, "battery", lambda: (True, 100))
    stub = tmp_path / "stub-eval"
    stub.write_text(STUB.format(python=sys.executable), encoding="utf-8")
    stub.chmod(0o755)
    (tmp_path / "dataset.jsonl").write_text(
        "".join(json.dumps({"id": f"x-{n}", "text": "t"}) + "\n" for n in range(1, 8)),
        encoding="utf-8",
    )
    (tmp_path / "protocol.md").write_text("protocol v1", encoding="utf-8")
    monkeypatch.setenv("STUB_LOG", str(tmp_path / "calls.log"))

    def run(*extra):
        return module.main(
            [
                "run", "--dataset", str(tmp_path / "dataset.jsonl"), "--model", "m",
                "--workdir", str(tmp_path / "work"), "--chunk-size", "3",
                "--protocol", str(tmp_path / "protocol.md"), "--evaluator", str(stub), *extra,
            ]
        )  # fmt: skip

    def calls():
        log = tmp_path / "calls.log"
        return log.read_text().split() if log.exists() else []

    def manifest():
        return json.loads((tmp_path / "work" / "manifest.json").read_text())

    return type(
        "Harness",
        (),
        {
            "run": staticmethod(run),
            "calls": staticmethod(calls),
            "manifest": staticmethod(manifest),
            "module": module,
            "dir": tmp_path,
        },
    )


def test_blocks_cover_the_dataset_in_order_and_a_rerun_resumes(blocks):
    assert blocks.run("--only", "0") == 0
    manifest = blocks.manifest()
    assert [b["ids"] for b in manifest["blocks"]] == [
        ["x-1", "x-2", "x-3"],
        ["x-4", "x-5", "x-6"],
        ["x-7"],
    ]
    assert [b["status"] for b in manifest["blocks"]] == ["done", "pending", "pending"]
    assert blocks.run() == 0  # resumes: block 0 is not run again
    assert blocks.calls() == ["block-00.jsonl", "block-01.jsonl", "block-02.jsonl"]
    assert all(b["status"] == "done" for b in blocks.manifest()["blocks"])


def test_a_transport_error_is_replayed_once_and_a_schema_error_is_final(blocks, monkeypatch):
    monkeypatch.setenv("STUB_TRANSPORT", "x-2")
    monkeypatch.setenv("STUB_SCHEMA", "x-5")
    assert blocks.run() == 0
    manifest = blocks.manifest()
    assert list(manifest["retries"]) == ["x-2"]  # x-5 is not replayed
    assert blocks.calls().count("retry-x-2.jsonl") == 1
    assert [e["id"] for e in manifest["blocks"][1]["errors"]] == ["x-5"]


def test_it_refuses_a_manifest_made_for_another_dataset_or_protocol(blocks):
    assert blocks.run("--only", "0") == 0
    (blocks.dir / "protocol.md").write_text("protocol v2", encoding="utf-8")
    assert blocks.run() == blocks.module.EXIT_SETUP
    (blocks.dir / "protocol.md").write_text("protocol v1", encoding="utf-8")
    (blocks.dir / "dataset.jsonl").write_text('{"id": "z-1", "text": "t"}\n', encoding="utf-8")
    assert blocks.run() == blocks.module.EXIT_SETUP


def test_a_result_for_another_model_is_rejected_and_the_block_stays_pending(blocks, monkeypatch):
    monkeypatch.setenv("STUB_MODEL", "another-model")
    assert blocks.run() == blocks.module.EXIT_INVALID
    assert [b["status"] for b in blocks.manifest()["blocks"]] == ["pending"] * 3


def test_a_model_replaced_during_the_run_is_caught_before_the_next_block(blocks, monkeypatch):
    assert blocks.run("--only", "0") == 0
    monkeypatch.setattr(
        blocks.module, "served", lambda host, model: {"digest": "d2", "ollama_version": "t"}
    )
    assert blocks.run() == blocks.module.EXIT_INVALID
    assert blocks.calls() == ["block-00.jsonl"]


def test_it_stops_between_blocks_when_the_battery_is_low(blocks, monkeypatch):
    monkeypatch.setattr(blocks.module, "battery", lambda: (False, 9))
    assert blocks.run() == blocks.module.EXIT_BATTERY
    assert blocks.calls() == []
    monkeypatch.setattr(blocks.module, "battery", lambda: (False, 60))
    assert blocks.run() == 0
