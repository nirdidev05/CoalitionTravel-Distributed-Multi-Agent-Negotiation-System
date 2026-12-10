"""Merge the LoRA adapter into the bf16 base and produce a Q4_K_M GGUF that Ollama can import.

Why not just ship the adapter?  Ollama 0.40.16 rejects it (``ollama create`` with an ``ADAPTER`` line
answers "LoRA adapters are no longer supported", checked on 2026-12-04 with a valid base), and its
safetensors import does not know Qwen2 ("unsupported MLX architecture"). The one road in is a GGUF
file (``FROM ./model.gguf``), so the chain is:

    adapter + bf16 base --PEFT merge--> merged HF model --llama.cpp convert--> bf16 GGUF
                                                       --llama.cpp quantize--> Q4_K_M GGUF

Q4_K_M is what ``qwen2.5:7b`` uses in Ollama, so the comparison base/fine-tuned stays fair.

    python export_gguf.py --adapter run/adapter --out gguf            # the real export
    python export_gguf.py --rehearsal --out /tmp/rehearsal            # same chain on a tiny random
                                                                       # model: finds toolchain problems
                                                                       # in minutes, not after the run

Needs internet (clone of llama.cpp, base model from the Hub), ~31 GB of temporary disk at the peak and ~20 GB of
RAM for the 7B. Run it in a CPU session if the GPU is not needed any more: it uses no GPU. It only
reads the adapter. Third-party code run here: the llama.cpp converter and its ``llama-quantize``.

llama.cpp is taken at the commit the real 7B export ran with (``LLAMA_CPP_COMMIT``), not at the
tip of master. ``export_report.json`` is written as soon as the quantised file exists (size,
SHA-256) and completed once its header has been read back: a failed header check leaves a report
that says so (``"inspection": "FAILED: ..."``) and the exit code is 3, never a file without one.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LLAMA_CPP = "https://github.com/ggml-org/llama.cpp"
# The commit of the real 7B export of 2026-12-06: converter, build and llama-quantize ran to the end
# and wrote a 4.68 GB Q4_K_M file. Pinned so that a new run uses the same converter, not whatever
# master is that day; ``--llama-ref master`` asks for the latest instead.
LLAMA_CPP_COMMIT = "8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b"
KAGGLE = Path("/kaggle")
EXPECTED_7B_GB = (3.8, 5.6)  # a Q4_K_M 7B is about 4.7 GB


def log(message: str) -> None:
    print(f"[export {time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(cmd: list[str], **kwargs) -> None:
    log("$ " + " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, **kwargs)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def refuse_read_only(path: Path, what: str) -> None:
    """Fail early, with a clear message, rather than on a read-only file system half-way through."""
    inputs = (KAGGLE / "input").resolve()
    resolved = path.resolve()
    if KAGGLE.is_dir() and (resolved == inputs or inputs in resolved.parents):
        raise SystemExit(
            f"{what} {path} is under {inputs}, which is read-only: write the results under "
            "/kaggle/working and the scratch files under /kaggle/temp"
        )


def scratch_dirs(work: str | None, cache: str | None) -> tuple[Path, Path | None]:
    """Scratch folder and Hugging Face cache, the same rule as train_qlora.py.

    The training run downloads the 15 GB base model into ``<scratch>/hf``; the export must find it
    there (no second download, and ``--free-cache`` can free it). ``<scratch>`` is /kaggle/temp when
    that folder exists and /tmp otherwise: on the Kaggle runtime of 2026-12-04 /kaggle/temp does not
    exist, so everything lives in /tmp. Off Kaggle the default Hugging Face cache is used.
    """
    temp = KAGGLE / "temp" if (KAGGLE / "temp").is_dir() else Path("/tmp")
    chosen_work = Path(work) if work else temp / "export"
    chosen_cache = Path(cache) if cache else (temp / "hf" if KAGGLE.is_dir() else None)
    return chosen_work, chosen_cache


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


# --- llama.cpp ----------------------------------------------------------------------------------


def is_commit(ref: str) -> bool:
    return len(ref) == 40 and all(char in "0123456789abcdef" for char in ref.lower())


def fetch_ref(directory: Path, ref: str) -> None:
    """Shallow checkout of one commit: ``git clone --branch`` takes a name, never a commit id."""
    directory.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(directory)]
    run([*git, "init", "-q"])
    run([*git, "fetch", "--depth", "1", LLAMA_CPP, ref])
    run([*git, "checkout", "-q", "FETCH_HEAD"])


def llama_cpp_checkout(directory: Path, ref: str) -> str:
    if not (directory / "convert_hf_to_gguf.py").is_file():
        if is_commit(ref):
            try:
                fetch_ref(directory, ref)
            except subprocess.CalledProcessError:
                log(f"WARNING: commit {ref} could not be fetched: using the tip of master instead")
                fetch_ref(directory, "master")
        else:
            cmd = ["git", "clone", "--depth", "1"]
            if ref != "master":
                cmd += ["--branch", ref]
            run([*cmd, LLAMA_CPP, str(directory)])
    head = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    log(f"llama.cpp at {head}")
    if is_commit(ref) and head != ref:
        log(f"WARNING: this is not the pinned commit {ref}")
    return head


def ensure_build_tools() -> None:
    if shutil.which("cmake") is None:
        log("cmake not found: installing it with pip")
        run([sys.executable, "-m", "pip", "install", "-q", "cmake"])
    if not any(shutil.which(c) for c in ("g++", "c++", "clang++")):
        log("no C++ compiler found: trying apt-get")
        run(["apt-get", "install", "-y", "-qq", "build-essential"])


def build_quantize(llama: Path) -> Path:
    ensure_build_tools()
    build = llama / "build"
    run(
        [
            "cmake",
            "-S",
            str(llama),
            "-B",
            str(build),
            "-DGGML_CUDA=OFF",
            "-DLLAMA_CURL=OFF",  # older trees; newer ones only warn that it is deprecated
            "-DLLAMA_OPENSSL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
        ]
    )
    run(
        [
            "cmake",
            "--build",
            str(build),
            "--target",
            "llama-quantize",
            "-j",
            str(os.cpu_count() or 2),
        ]
    )
    for candidate in (build / "bin" / "llama-quantize", build / "llama-quantize"):
        if candidate.is_file():
            return candidate
    raise SystemExit("llama-quantize was built but not found under build/")


def python_env(llama: Path) -> dict:
    return {**os.environ, "PYTHONPATH": f"{llama / 'gguf-py'}:{os.environ.get('PYTHONPATH', '')}"}


# --- merge --------------------------------------------------------------------------------------


def merge(
    base: str,
    adapter: Path,
    merged_dir: Path,
    cache: Path | None,
    check: bool = False,
    free_cache: bool = False,
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"cache_dir": str(cache)} if cache else {}
    log(f"loading {base} in bf16 on CPU")
    model = (
        AutoModelForCausalLM.from_pretrained(
            base, dtype=torch.bfloat16, low_cpu_mem_usage=True, **kwargs
        )
        if _new_transformers()
        else AutoModelForCausalLM.from_pretrained(
            base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, **kwargs
        )
    )
    model = PeftModel.from_pretrained(model, str(adapter)).eval()
    probe = None
    if check:  # rehearsal: the merged model must give the same logits as base + adapter
        tok = AutoTokenizer.from_pretrained(base, **kwargs)
        probe = tok("Reference date: 2027-01-23. Je pars de Lyon pour Alger.", return_tensors="pt")
        with torch.no_grad():
            before = model(**probe).logits.float()
            with model.disable_adapter():
                plain = model(**probe).logits.float()
        effect = (before - plain).abs().max().item()
    merged = model.merge_and_unload()
    if any("lora" in name for name, _ in merged.named_parameters()):
        raise SystemExit("the merge left LoRA parameters in the model")
    if check:
        with torch.no_grad():
            after = merged(**probe).logits.float()
        diff = (before - after).abs().max().item()
        log(
            f"merge check: the adapter moves the logits by {effect:.3f}; merged vs base+adapter differ by {diff:.5f}"
        )
        # The difference must be bf16 rounding only, and the check must not be vacuous.
        if effect < 0.5 or diff > 0.1 * effect:
            raise SystemExit("the merged model does not reproduce base + adapter")
    merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(base, **kwargs).save_pretrained(merged_dir)
    del model, merged
    gc.collect()
    if free_cache and cache is not None:  # only this model's folder, never the whole cache
        repo_dir = cache / ("models--" + base.replace("/", "--"))
        if repo_dir.is_dir():
            shutil.rmtree(repo_dir, ignore_errors=True)
            log(f"freed the download of {base} ({free_gb(merged_dir):.1f} GB free)")


def _new_transformers() -> bool:
    import transformers
    from packaging.version import Version

    return Version(transformers.__version__) >= Version("4.56")


# --- GGUF ---------------------------------------------------------------------------------------


def inspect_gguf(path: Path, llama: Path, expect_arch: str = "qwen2") -> dict:
    """Read the header of the produced file: the right architecture, a plausible size."""
    # The gguf package shipped inside llama.cpp goes first: it is the copy that wrote the file.
    # A bare "import gguf" can also find a FOLDER named gguf beside this script (on Kaggle the
    # output folder /kaggle/working/gguf sits next to /kaggle/working/export_gguf.py) and import
    # it as an empty namespace package: that crashed the real 7B export on 2026-12-06, after the
    # file had been written.
    package = str(llama / "gguf-py")
    sys.path[:] = [package, *(entry for entry in sys.path if entry != package)]
    for name in [name for name in sys.modules if name == "gguf" or name.startswith("gguf.")]:
        del sys.modules[name]
    importlib.invalidate_caches()
    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    field = reader.fields["general.architecture"]
    arch = bytes(field.parts[field.data[0]]).decode()
    info = {
        "architecture": arch,
        "tensors": len(reader.tensors),
        "size_gb": round(path.stat().st_size / 2**30, 3),
    }
    if arch != expect_arch:
        raise SystemExit(f"{path.name}: architecture {arch!r}, expected {expect_arch!r}")
    return info


def export(
    args: argparse.Namespace,
    base: str,
    adapter: Path,
    out: Path,
    work: Path,
    cache: Path | None,
    check: bool,
) -> dict:
    llama = Path(args.llama_cpp_dir) if args.llama_cpp_dir else work / "llama.cpp"
    head = llama_cpp_checkout(llama, args.llama_ref)
    started = time.time()

    merged_dir = work / "merged"
    shutil.rmtree(merged_dir, ignore_errors=True)
    merge(base, adapter, merged_dir, cache, check=check, free_cache=args.free_cache)
    log(f"merged model saved ({free_gb(work):.1f} GB free)")

    full = work / "merged-bf16.gguf"
    run(
        [
            sys.executable,
            str(llama / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outfile",
            str(full),
            "--outtype",
            "bf16",
        ],
        env=python_env(llama),
    )
    shutil.rmtree(merged_dir, ignore_errors=True)

    quantiser = build_quantize(llama)
    target = out / f"model-{args.quant}.gguf"
    run([str(quantiser), str(full), str(target), args.quant])
    full.unlink(missing_ok=True)

    # llama-quantize exited 0, so the file is complete: record it before anything else can go wrong.
    size = target.stat().st_size
    entry = {"sha256": sha256(target), "size_bytes": size, "size_gb": round(size / 2**30, 3)}
    report = {
        "llama_cpp": head,
        "quant": args.quant,
        "gguf": {target.name: entry},
        "inspection": "not run",
    }
    write_report(out, report)
    try:
        entry.update(inspect_gguf(target, llama))
        report["inspection"] = "ok"
        log(f"quantised GGUF: {entry}")
    except (Exception, SystemExit) as exc:  # noqa: BLE001  the file exists: say it was not read back
        report["inspection"] = f"FAILED: {type(exc).__name__}: {exc}"
        log(f"WARNING: {target.name} was written but its header could not be checked: {exc}")
    report["seconds"] = round(time.time() - started, 1)
    write_report(out, report)  # the report on disk always shows the outcome of the header check
    return report


def write_report(out: Path, report: dict) -> None:
    (out / "export_report.json").write_text(json.dumps(report, indent=2))


# --- rehearsal ----------------------------------------------------------------------------------


def make_rehearsal_inputs(work: Path, cache: Path | None) -> tuple[str, Path]:
    """A tiny random Qwen2 (real tokenizer) and a non-trivial random adapter for it."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    kwargs = {"cache_dir": str(cache)} if cache else {}
    tiny = work / "tiny_base"
    adapter = work / "tiny_adapter"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, **kwargs)
    config = Qwen2Config(
        vocab_size=151936,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        bos_token_id=151643,
        eos_token_id=151645,
        pad_token_id=151643,
        rope_theta=1000000.0,
    )
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(tiny, safe_serialization=True)
    tok.save_pretrained(tiny)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    with (
        torch.no_grad()
    ):  # LoRA starts as a no-op (B = 0): make it do something so the merge is tested
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.05)
    peft_model.save_pretrained(adapter)
    return str(tiny), adapter


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--adapter", help="folder with adapter_config.json (not needed with --rehearsal)"
    )
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--base", default=BASE_MODEL, help="base model Hub id or local folder")
    p.add_argument("--quant", default="Q4_K_M", help="llama-quantize type")
    p.add_argument(
        "--llama-cpp-dir", default=None, help="existing llama.cpp checkout (else cloned)"
    )
    p.add_argument(
        "--llama-ref",
        default=LLAMA_CPP_COMMIT,
        help="llama.cpp commit (40 hex digits), branch or tag; default: the pinned commit used on "
        "2026-12-06 ('master' takes the latest)",
    )
    p.add_argument("--work", default=None, help="scratch folder (the real export peaks at ~31 GB)")
    p.add_argument(
        "--cache",
        default=None,
        help="Hugging Face cache (default on Kaggle: <scratch>/hf, where train_qlora.py puts it)",
    )
    p.add_argument(
        "--free-cache",
        action="store_true",
        help="delete the base model download from the cache once merged (saves 15 GB of peak disk)",
    )
    p.add_argument(
        "--rehearsal", action="store_true", help="run the whole chain on a tiny random model"
    )
    args = p.parse_args(argv)

    out = Path(args.out)
    if args.work:
        refuse_read_only(Path(args.work), "--work")
    refuse_read_only(out, "--out")
    out.mkdir(parents=True, exist_ok=True)
    work, cache = scratch_dirs(args.work, args.cache)
    work.mkdir(parents=True, exist_ok=True)
    log(
        f"work folder {work} ({free_gb(work):.1f} GB free); output {out} ({free_gb(out):.1f} GB free)"
    )

    if args.rehearsal:
        base, adapter = make_rehearsal_inputs(work, cache)
        report = export(args, base, adapter, out, work, cache, check=True)
        report["rehearsal"] = True
        if report["inspection"] == "ok":
            log(
                "rehearsal OK: the toolchain works (the output file is a random tiny model, do not use it)"
            )
        else:
            log("rehearsal FAILED: the GGUF was written but its header could not be checked")
    else:
        if not args.adapter or not (Path(args.adapter) / "adapter_config.json").is_file():
            raise SystemExit("--adapter must be a folder holding adapter_config.json")
        if free_gb(work) < 34 and not Path(args.base).is_dir():
            log(
                f"WARNING: only {free_gb(work):.1f} GB free in {work}; the 7B export peaks at about 31 GB"
            )
        adapter = Path(args.adapter)
        report = export(args, args.base, adapter, out, work, cache, check=False)
        size = next(iter(report["gguf"].values()))["size_gb"]
        if not EXPECTED_7B_GB[0] <= size <= EXPECTED_7B_GB[1]:
            warning = f"{size} GB is outside the {EXPECTED_7B_GB} GB range expected for a Q4_K_M 7B"
            report.setdefault("warnings", []).append(warning)
            log(f"WARNING: {warning}")
        report["adapter_sha256"] = sha256(adapter / "adapter_model.safetensors")
        report["base"] = args.base

    write_report(out, report)
    log(f"done: {json.dumps(report['gguf'])} (header check: {report['inspection']})")
    return 0 if report["inspection"] == "ok" else 3


if __name__ == "__main__":
    sys.exit(main())
