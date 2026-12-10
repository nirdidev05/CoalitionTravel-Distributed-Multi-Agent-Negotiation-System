"""Freeze the fine-tuned model: record the SHA-256 of every artefact, check them later.

    python finetuning/freeze_model.py write --bundle ~/ft_out/coalition_seed0_ds021 \\
        --ollama-name qwen2.5-7b-coalition-s0
    python finetuning/freeze_model.py check [--require-ollama] [--bundle DIR]

``write`` cross-checks the artefacts against one another (the GGUF and the adapter against the export
report, the training data against ``dataset_freeze.json``, the adapter inside the zip against the
loose adapter), then writes ``finetuning/model_freeze.json``. It never overwrites an existing freeze:
a new training run gets a new bundle, a new name and a new freeze file.

``check`` re-hashes the bundle and, with ``--require-ollama``, compares the digest that Ollama serves
with the recorded one. It exits 1 on any drift, so a measurement can refuse to start on a model that
is not the frozen one. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
FREEZE = HERE / "model_freeze.json"
DATASET_FREEZE = HERE / "dataset_freeze.json"
OLLAMA_BLOBS = Path.home() / ".ollama" / "models" / "blobs"
GGUF = "model-Q4_K_M.gguf"
ADAPTER = "adapter_model.safetensors"
ZIP = "coalition_ft_seed0.zip"
MODELFILE = "Modelfile.finetuned"
BUNDLE_FILES = (
    GGUF,
    ADAPTER,
    "adapter_config.json",
    ZIP,
    "export_report.json",
    "run_summary.json",
    "log_history.json",
    "data_check.json",
    "notebook_run2_outputs.ipynb",
    MODELFILE,
)
RULE = (
    "Ces artefacts ne changent jamais. Un nouvel entraînement reçoit un nouveau dossier, un nouveau "
    "nom Ollama et un nouveau gel : on n'écrit jamais par-dessus."
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_in_zip(archive: Path, basename: str) -> str | None:
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.namelist():
            if member.rsplit("/", 1)[-1] == basename:
                digest = hashlib.sha256()
                with bundle.open(member) as handle:
                    for block in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(block)
                return digest.hexdigest()
    return None


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ollama(host: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        host.rstrip("/") + path, data, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def served_model(host: str, name: str) -> dict | None:
    """What this Ollama server says about ``name``; None when the server or the model is absent."""
    try:
        tags = ollama(host, "/api/tags")["models"]
        entry = next(m for m in tags if m["name"] in (name, f"{name}:latest"))
        shown = ollama(host, "/api/show", {"model": name})
        version = ollama(host, "/api/version")["version"]
    except (urllib.error.URLError, OSError, StopIteration, KeyError, ValueError):
        return None
    info = shown.get("model_info", {})
    return {
        "digest": entry["digest"],
        "size_bytes": entry["size"],
        "server_version": version,
        "template_sha256": hashlib.sha256(shown.get("template", "").encode()).hexdigest(),
        "gguf_sampling_defaults": {k: v for k, v in sorted(info.items()) if "sampling" in k},
    }


def describe(bundle: Path) -> dict[str, dict]:
    return {
        name: {"bytes": (bundle / name).stat().st_size, "sha256": sha256_of(bundle / name)}
        for name in BUNDLE_FILES
    }


def cross_checks(bundle: Path, files: dict[str, dict]) -> list[str]:
    """Facts that must agree before anything is frozen; each failure is one sentence."""
    problems = []
    export = read_json(bundle / "export_report.json")
    run = read_json(bundle / "run_summary.json")
    dataset = read_json(DATASET_FREEZE)
    shipped = export["gguf"][GGUF]
    if shipped["sha256"] != files[GGUF]["sha256"] or shipped["size_bytes"] != files[GGUF]["bytes"]:
        problems.append("the GGUF is not the one described by export_report.json")
    if export["adapter_sha256"] != files[ADAPTER]["sha256"]:
        problems.append("the adapter is not the one the GGUF was exported from")
    if sha256_in_zip(bundle / ZIP, ADAPTER) != files[ADAPTER]["sha256"]:
        problems.append("the adapter inside the zip differs from the loose adapter")
    if run["dataset"]["version"] != dataset["version"]:
        problems.append("the run used another dataset version than dataset_freeze.json")
    for name in ("train.jsonl", "validation.jsonl"):
        if run["sha256"][name] != dataset["files"][name]:
            problems.append(f"{name} used for training is not the frozen {name}")
    if run.get("stopped_by_time_limit"):
        problems.append("the run was stopped by the time limit")
    return problems


def record(bundle: Path, name: str, host: str, files: dict[str, dict]) -> dict:
    run = read_json(bundle / "run_summary.json")
    export = read_json(bundle / "export_report.json")
    args = run["environment"]["args"]
    served = served_model(host, name)
    base = served_model(host, "qwen2.5:7b")
    return {
        "schema": 1,
        "name": bundle.name,
        "frozen_on": date.today().isoformat(),
        "rule": RULE,
        "bundle_dir": "~/" + str(bundle.relative_to(Path.home())),
        "base_model": {
            "huggingface": run["base_model"],
            "revision": None,
            "note": "revision not recorded by the training run (adapter_config.revision is null)",
        },
        "dataset": {
            "version": run["dataset"]["version"],
            "freeze_file": "finetuning/dataset_freeze.json",
            "freeze_file_sha256": sha256_of(DATASET_FREEZE),
            "train_sha256": run["sha256"]["train.jsonl"],
            "validation_sha256": run["sha256"]["validation.jsonl"],
        },
        "training": {
            "seed": args["seed"],
            "epochs": run["epochs_done"],
            "steps": run["steps"],
            "learning_rate": args["lr"],
            "lora": {
                "r": args["lora_r"],
                "alpha": args["lora_alpha"],
                "dropout": args["lora_dropout"],
            },
            "max_len": args["max_len"],
            "per_device_batch": args["per_device_batch"],
            "grad_accum": args["grad_accum"],
            "trainable_parameters": run["trainable_parameters"],
            "train_examples": run["stats"]["train"]["examples"],
            "validation_examples": run["stats"]["validation"]["examples"],
            "eval_loss_first": run["eval_loss_first"],
            "eval_loss_best": run["eval_loss_best"],
            "train_loss_mean": run["train_loss_mean"],
            "wall_minutes": run["wall_minutes"],
            "generation_check_on_validation": {
                key: run["generation_check"][key]
                for key in ("examples", "valid_json", "exact_match")
            },
            "environment": {
                key: run["environment"][key]
                for key in ("python", "torch", "transformers", "peft", "bitsandbytes", "cuda")
            }
            | {"gpu": run["environment"]["gpu"]["name"]},
        },
        "export": {
            "llama_cpp_commit": export["llama_cpp"],
            "quantisation": export["quant"],
            "architecture": export["gguf"][GGUF]["architecture"],
            "tensors": export["gguf"][GGUF]["tensors"],
            "inspection": export["inspection"],
            "seconds": export["seconds"],
        },
        "files": files,
        "ollama": {
            "name": name,
            "digest": served["digest"] if served else None,
            "server_version": served["server_version"] if served else None,
            "blob_sha256": files[GGUF]["sha256"],
            "template_copied_from": "qwen2.5:7b",
            "template_copied_from_digest": base["digest"] if base else None,
            "template_sha256": served["template_sha256"] if served else None,
            "gguf_sampling_defaults": served["gguf_sampling_defaults"] if served else None,
        },
    }


def write(args: argparse.Namespace) -> int:
    if FREEZE.exists():
        print(f"{FREEZE.name} exists: a freeze is never rewritten (new run = new freeze).")
        return 1
    bundle = args.bundle.expanduser().resolve()
    missing = [name for name in BUNDLE_FILES if not (bundle / name).is_file()]
    if missing:
        print(f"missing from {bundle}: {', '.join(missing)}")
        return 1
    files = describe(bundle)
    problems = cross_checks(bundle, files)
    if served_model(args.host, args.ollama_name) is None:
        problems.append(f"Ollama at {args.host} does not serve {args.ollama_name!r}")
    if not (OLLAMA_BLOBS / f"sha256-{files[GGUF]['sha256']}").is_file():
        problems.append("the GGUF blob is not in Ollama's store")
    if problems:
        print("not frozen:\n  - " + "\n  - ".join(problems))
        return 1
    FREEZE.write_text(
        json.dumps(record(bundle, args.ollama_name, args.host, files), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    print(f"frozen: {FREEZE}")
    for name, item in files.items():
        print(f"  {item['sha256']}  {item['bytes']:>12}  {name}")
    return 0


def check(args: argparse.Namespace) -> int:
    if not FREEZE.is_file():
        print("no model_freeze.json: nothing is frozen yet")
        return 1
    frozen = read_json(FREEZE)
    bundle = (args.bundle or Path(frozen["bundle_dir"])).expanduser()
    problems = []
    for name, expected in frozen["files"].items():
        path = bundle / name
        if not path.is_file():
            problems.append(f"{name}: missing")
        elif path.stat().st_size != expected["bytes"] or sha256_of(path) != expected["sha256"]:
            problems.append(f"{name}: differs from the frozen file")
    if sha256_of(DATASET_FREEZE) != frozen["dataset"]["freeze_file_sha256"]:
        problems.append("dataset_freeze.json changed since the model was frozen")
    served = served_model(args.host, frozen["ollama"]["name"])
    if served is None:
        if args.require_ollama:
            problems.append(f"Ollama at {args.host} does not serve {frozen['ollama']['name']!r}")
    elif served["digest"] != frozen["ollama"]["digest"]:
        problems.append("the digest Ollama serves is not the frozen one")
    if problems:
        print("DRIFT:\n  - " + "\n  - ".join(problems))
        return 1
    print(f"ok: {len(frozen['files'])} files and the Ollama digest match {FREEZE.name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("write", "check"):
        step = sub.add_parser(name)
        step.add_argument("--host", default="http://localhost:11434")
        step.add_argument("--bundle", type=Path, required=name == "write")
    sub.choices["write"].add_argument("--ollama-name", required=True)
    sub.choices["check"].add_argument("--require-ollama", action="store_true")
    args = parser.parse_args(argv)
    return write(args) if args.command == "write" else check(args)


if __name__ == "__main__":
    sys.exit(main())
