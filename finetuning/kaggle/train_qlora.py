"""QLoRA fine-tuning of Qwen2.5-7B-Instruct on the CoalitionTravel extraction dataset.

One self-contained script, written for a free Kaggle GPU (one T4, 15 GB) but runnable anywhere:

    python train_qlora.py --check-data      # tokenise only: lengths, masks, template (no GPU)
    python train_qlora.py --smoke           # 5 steps on the real model: speed, memory, no NaN
    python train_qlora.py                   # the real run (about 3 epochs)

Design choices, all made to keep the run boring:

* plain Hugging Face ``Trainer`` + PEFT + bitsandbytes, no TRL (its API moves too often);
* loss on the assistant tokens only (system prompt and request are masked with -100);
* the prompt is rendered by the model's own chat template, exactly as at inference time, and
  every example is checked so that the masked prefix is *identical* to the prompt alone;
* no silent truncation: an example longer than ``--max-len`` stops the run;
* arguments renamed between library versions are passed after inspecting the signature;
* nothing is sent to an experiment tracker; everything is written to the output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

# Must be set before torch is imported: one visible GPU (a 4-bit model cannot use DataParallel)
# and a CUDA allocator that does not fragment on the 152k-token vocabulary logits.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
IM_END = "<|im_end|>"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
KAGGLE = Path("/kaggle")
DATA_FILES = ("train.jsonl", "validation.jsonl")


def log(message: str) -> None:
    print(f"[ft {time.strftime('%H:%M:%S')}] {message}", flush=True)


def fail(message: str) -> None:
    print(f"\n[ft] ERROR: {message}\n", file=sys.stderr, flush=True)
    raise SystemExit(2)


# --- arguments --------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", default="auto", help="folder with train.jsonl and validation.jsonl")
    p.add_argument("--train-file", default="train.jsonl")
    p.add_argument("--val-file", default="validation.jsonl")
    p.add_argument(
        "--model", default=BASE_MODEL, help="Hub id or local folder; 'auto' = look in /kaggle/input"
    )
    p.add_argument(
        "--output",
        default="auto",
        help="run folder (auto: /kaggle/working/run, or ./run off Kaggle; on Kaggle a relative path "
        "is taken inside /kaggle/working and nothing is ever written under /kaggle/input)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument(
        "--max-len", type=int, default=1024, help="longer examples stop the run (max seen: 740)"
    )
    p.add_argument("--per-device-batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8, help="effective batch = batch x accum")
    p.add_argument("--eval-steps", type=int, default=50)
    p.add_argument("--patience", type=int, default=3, help="evaluations without improvement")
    p.add_argument(
        "--no-4bit", action="store_true", help="load the model unquantised (local tests)"
    )
    p.add_argument("--compute-dtype", choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    p.add_argument(
        "--gen-eval", type=int, default=60, help="validation examples decoded at the end"
    )
    p.add_argument("--max-train", type=int, default=0, help="keep the first N training examples")
    p.add_argument("--max-eval", type=int, default=0, help="keep the first N validation examples")
    p.add_argument("--max-hours", type=float, default=8.0, help="stop cleanly after this wall time")
    p.add_argument("--check-data", action="store_true", help="tokenise and report, then stop")
    p.add_argument("--smoke", action="store_true", help="5 steps, tiny evaluation, then stop")
    p.add_argument("--keep-checkpoints", action="store_true")
    args = p.parse_args(argv)
    if args.smoke:
        args.max_steps = 5
        args.eval_steps = 5
        args.max_eval = args.max_eval or 16
        args.gen_eval = 4
        args.max_hours = min(args.max_hours, 1.0)
    return args


# --- paths ------------------------------------------------------------------------------------


def _shallow(path: Path, root: Path, depth: int = 6) -> bool:
    """Look only a few levels under /kaggle/input (a Kaggle Model nests several folders)."""
    return len(path.relative_to(root).parts) <= depth


def find_data_dir(requested: str, train_file: str) -> Path:
    if requested != "auto":
        path = Path(requested)
        if not (path / train_file).is_file():
            if not path.is_dir():
                fail(f"the data folder {path} does not exist")
            nearby = sorted({str(p.parent) for p in path.rglob(train_file)})
            held = sorted(entry.name for entry in path.iterdir())[:12]
            fail(
                f"{path / train_file} not found. The folder holds {held}."
                + (f" {train_file} is in: {nearby}." if nearby else "")
            )
        return path
    candidates = [Path.cwd(), Path("data/finetuning/v0.2.1")]
    root = KAGGLE / "input"
    if root.is_dir():
        candidates += sorted(p.parent for p in root.rglob(train_file) if _shallow(p, root))
    found = [path for path in candidates if (path / train_file).is_file()]
    if len(found) > 1:
        log(f"several folders hold {train_file}: {[str(f) for f in found]}; using the first")
    if found:
        return found[0]
    fail(
        f"{train_file} not found. On Kaggle, attach the dataset in 'Add Input'; "
        "locally, pass --data data/finetuning/v0.2.1"
    )
    raise AssertionError  # unreachable


def find_local_model() -> Path | None:
    """A Qwen2.5-7B-Instruct attached through Kaggle 'Models' (layout varies: search by content)."""
    root = KAGGLE / "input"
    if not root.is_dir():
        return None
    for config in sorted(root.rglob("config.json")):
        if not _shallow(config, root):
            continue
        try:
            cfg = json.loads(config.read_text())
        except (OSError, ValueError):
            continue
        shape = (cfg.get("model_type"), cfg.get("hidden_size"), cfg.get("num_hidden_layers"))
        has_weights = any(config.parent.glob("*.safetensors"))
        if (
            shape == ("qwen2", 3584, 28)
            and has_weights
            and (config.parent / "tokenizer.json").exists()
        ):
            return config.parent
    return None


def output_dir(requested: str) -> Path:
    """Where the run writes its results.

    On Kaggle only /kaggle/working is writable: /kaggle/input (the dataset, the attached models)
    is read-only. A relative path is therefore taken inside /kaggle/working ("working/run" means
    /kaggle/working/run), never relative to the current folder (which may be the dataset folder),
    and a path that points into /kaggle/input is replaced by /kaggle/working/run with a warning
    instead of failing on a read-only file system.
    """
    if not KAGGLE.is_dir():  # not on Kaggle: the path as given (default ./run)
        return Path("run" if requested == "auto" else requested)
    working = KAGGLE / "working"
    default = working / "run"
    if requested == "auto":
        path = default
    elif requested.startswith("working/"):  # "working/run" means /kaggle/working/run
        path = KAGGLE / requested
    else:  # an absolute path stays itself
        path = working / requested
    inputs = (KAGGLE / "input").resolve()
    resolved = path.resolve()
    if resolved == inputs or inputs in resolved.parents:
        log(f"WARNING: {resolved} is inside {inputs} (read-only); writing to {default} instead")
        return default
    return path


def cache_dir() -> Path | None:
    """Keep the 15 GB model download out of /kaggle/working (its 20 GB limit applies to outputs)."""
    for candidate in (KAGGLE / "temp", Path("/tmp")):
        if KAGGLE.is_dir() and candidate.is_dir():
            return candidate / "hf"
    return None


# --- data -------------------------------------------------------------------------------------


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path, limit: int = 0) -> list[list[dict]]:
    rows: list[list[dict]] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            messages = json.loads(line)["messages"]
            roles = [m["role"] for m in messages]
            if roles != ["system", "user", "assistant"]:
                fail(f"{path.name} line {number}: roles {roles}, expected system/user/assistant")
            if not all(isinstance(m["content"], str) and m["content"] for m in messages):
                fail(f"{path.name} line {number}: empty message")
            try:
                json.loads(messages[2]["content"])
            except ValueError:
                fail(f"{path.name} line {number}: the assistant message is not JSON")
            rows.append(messages)
            if limit and len(rows) >= limit:
                break
    return rows


def encode(tok, messages: list[dict], max_len: int) -> dict:
    """Token ids and labels for one example; labels are -100 everywhere except the answer.

    The prompt is the chat template applied to system + user with the generation prompt, i.e.
    what the model receives at inference; the answer is the compact JSON followed by <|im_end|>.
    """
    prompt = tok.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
    full = prompt + messages[2]["content"] + IM_END
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    cut = len(prompt)
    labels = [-100 if start < cut else token for token, (start, _end) in zip(ids, offsets)]
    n_prompt = sum(1 for label in labels if label == -100)
    straddling = [1 for (start, end) in offsets if start < cut < end]
    if straddling:
        fail("a token straddles the prompt/answer boundary: the loss mask would be wrong")
    if tok(prompt, add_special_tokens=False)["input_ids"] != ids[:n_prompt]:
        fail("the prompt tokenises differently alone and inside the full text (boundary merge)")
    if len(ids) > max_len:
        fail(f"an example has {len(ids)} tokens, above --max-len {max_len}: refusing to truncate")
    if ids[-1] != tok.convert_tokens_to_ids(IM_END):
        fail("the sequence does not end with <|im_end|>")
    return {"input_ids": ids, "labels": labels, "n_prompt": n_prompt}


def encode_all(tok, rows: list[list[dict]], max_len: int) -> list[dict]:
    return [encode(tok, messages, max_len) for messages in rows]


def describe(name: str, encoded: list[dict]) -> dict:
    lengths = sorted(len(e["input_ids"]) for e in encoded)
    answer = sorted(len(e["input_ids"]) - e["n_prompt"] for e in encoded)

    def pct(values: list[int], q: float) -> int:
        return values[min(len(values) - 1, int(q * len(values)))]

    stats = {
        "examples": len(encoded),
        "tokens_total": sum(lengths),
        "tokens_mean": round(sum(lengths) / len(lengths), 1),
        "tokens_p50": pct(lengths, 0.5),
        "tokens_p95": pct(lengths, 0.95),
        "tokens_max": lengths[-1],
        "answer_tokens_mean": round(sum(answer) / len(answer), 1),
        "answer_tokens_max": answer[-1],
        "loss_share": round(sum(answer) / sum(lengths), 4),
    }
    log(f"{name}: {stats}")
    return stats


def check_template(tok, rows: list[list[dict]]) -> None:
    """The chat template must still render system + user + assistant header as Qwen/Ollama do."""
    first = rows[0]
    prompt = tok.apply_chat_template(first[:2], tokenize=False, add_generation_prompt=True)
    expected = (
        f"<|im_start|>system\n{first[0]['content']}{IM_END}\n"
        f"<|im_start|>user\n{first[1]['content']}{IM_END}\n<|im_start|>assistant\n"
    )
    if prompt != expected:
        fail(
            "the chat template of this tokenizer does not render the ChatML prompt expected by Ollama"
        )
    if tok.convert_tokens_to_ids(IM_END) in (None, tok.unk_token_id):
        fail("<|im_end|> is not a single token of this tokenizer")


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[row, :n] = torch.tensor(b["input_ids"])
            labels[row, :n] = torch.tensor(b["labels"])
            mask[row, :n] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


class ListDataset:
    def __init__(self, items: list[dict]):
        self.items = [{"input_ids": i["input_ids"], "labels": i["labels"]} for i in items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        return self.items[index]


# --- model ------------------------------------------------------------------------------------


def pick_dtype(torch, requested: str):
    if requested != "auto":
        return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[requested]
    if torch.cuda.is_available():
        # bf16 only where it is native (Ampere and later). A T4 (7.5) emulates it, slowly.
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.float32


def environment(torch, args: argparse.Namespace) -> dict:
    import peft
    import transformers

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "cuda": torch.version.cuda,
        "gpu": None,
    }
    try:
        import bitsandbytes

        info["bitsandbytes"] = bitsandbytes.__version__
    except Exception as exc:  # noqa: BLE001 - reported, not fatal on CPU/MPS
        info["bitsandbytes"] = f"unavailable ({type(exc).__name__})"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = {
            "name": props.name,
            "memory_gb": round(props.total_memory / 2**30, 1),
            "capability": f"{props.major}.{props.minor}",
            "count_visible": torch.cuda.device_count(),
        }
    info["args"] = vars(args)
    return info


def load_model(torch, args: argparse.Namespace, model_id: str, dtype, cache: Path | None):
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM

    # `torch_dtype` was renamed `dtype` in transformers 4.56 (the old name still works, noisily).
    dtype_name = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    kwargs: dict = {dtype_name: dtype}
    if cache is not None:
        kwargs["cache_dir"] = str(cache)
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
        kwargs["attn_implementation"] = "sdpa"
    if not args.no_4bit:
        if not torch.cuda.is_available():
            fail("4-bit loading needs a CUDA GPU; add --no-4bit for a local test")
        try:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        except Exception as exc:  # noqa: BLE001
            fail(f"bitsandbytes is not usable ({exc!r}); run: pip install -U bitsandbytes")
    log(f"loading {model_id} (4-bit={not args.no_4bit}, compute={dtype})")
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not torch.cuda.is_available():
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = model.to(device)
    return model


def add_lora(torch, model, args: argparse.Namespace):
    from peft import LoraConfig, get_peft_model

    model.config.use_cache = False
    if hasattr(
        model, "activation_checkpointing_enable"
    ):  # transformers 5: the old name is deprecated
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, config)
    # fp16 mixed precision refuses fp16 trainable weights ("Attempting to unscale FP16 gradients").
    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"LoRA r={args.lora_r} alpha={args.lora_alpha}: {trainable:,} trainable parameters")
    if (
        args.model == BASE_MODEL
        and (args.lora_r, args.lora_alpha) == (16, 32)
        and trainable != 40_370_176
    ):
        log(
            "WARNING: expected 40,370,176 trainable parameters for Qwen2.5-7B with r=16 on 7 modules"
        )
    return model, trainable


# --- generation check --------------------------------------------------------------------------


def generate_check(torch, model, tok, rows: list[list[dict]], count: int, batch: int = 8) -> dict:
    """Greedy decoding of validation examples, strictly parsed: a sanity check, not the evaluation."""
    if count <= 0:
        return {}
    rows = rows[:count]
    model.eval()
    model.config.use_cache = True
    tok.padding_side = "left"
    device = next(model.parameters()).device
    stops = [tok.convert_tokens_to_ids(IM_END)]
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    if eos is not None and eos != tok.unk_token_id:
        stops.append(eos)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][1]["content"]))
    outputs: dict[int, str] = {}
    for start in range(0, len(order), batch):
        chunk = order[start : start + batch]
        prompts = [
            tok.apply_chat_template(rows[i][:2], tokenize=False, add_generation_prompt=True)
            for i in chunk
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            generated = model.generate(
                **enc,
                max_new_tokens=512,
                do_sample=False,
                eos_token_id=stops,
                pad_token_id=tok.pad_token_id,
            )
        for row, i in enumerate(chunk):
            text = tok.decode(generated[row, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            outputs[i] = text.strip()
    valid = exact = 0
    field_hits: dict[str, list[int]] = {}
    failures = []
    for i, messages in enumerate(rows):
        expected = json.loads(messages[2]["content"])
        try:
            predicted = json.loads(outputs[i])
        except ValueError:
            failures.append({"index": i, "problem": "invalid JSON", "output": outputs[i][:300]})
            continue
        if not isinstance(predicted, dict):
            failures.append({"index": i, "problem": "not an object", "output": outputs[i][:300]})
            continue
        valid += 1
        wrong = [k for k in expected if predicted.get(k) != expected[k]]
        for key in expected:
            field_hits.setdefault(key, []).append(int(predicted.get(key) == expected[key]))
        if not wrong and set(predicted) == set(expected):
            exact += 1
        else:
            failures.append(
                {"index": i, "problem": f"wrong fields {wrong}", "output": outputs[i][:300]}
            )
    n = len(rows)
    report = {
        "examples": n,
        "valid_json": valid,
        "exact_match": exact,
        "valid_json_rate": round(valid / n, 4),
        "exact_match_rate": round(exact / n, 4),
        "field_accuracy": {k: round(sum(v) / len(v), 3) for k, v in sorted(field_hits.items())},
        "first_failures": failures[:8],
    }
    log(f"generation check: valid JSON {valid}/{n}, exact match {exact}/{n}")
    return report


# --- training ---------------------------------------------------------------------------------


def make_callbacks(torch, args: argparse.Namespace, started: float):
    from transformers import EarlyStoppingCallback, TrainerCallback

    class Watch(TrainerCallback):
        diverged = False
        timed_out = False
        train_started = None

        def on_train_begin(self, _args, _state, _control, **_kw):
            Watch.train_started = time.time()

        def on_log(self, _args, state, control, logs=None, **_kw):
            logs = logs or {}
            loss = logs.get("loss")
            if loss is not None and not math.isfinite(loss):
                Watch.diverged = True
                control.should_training_stop = True
            if "loss" in logs or "eval_loss" in logs:
                peak = (
                    torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                )
                elapsed = (time.time() - started) / 60
                shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in logs.items()}
                pace = ""
                if loss is not None and Watch.train_started and state.global_step > 0:
                    per_step = (time.time() - Watch.train_started) / state.global_step
                    left = per_step * max(0, state.max_steps - state.global_step) / 60
                    pace = f" {per_step:.1f}s/step eta={left:.0f}min"
                log(
                    f"step {state.global_step}/{state.max_steps} {shown} "
                    f"peak_gpu={peak:.1f}GB t={elapsed:.1f}min{pace}"
                )

        def on_step_end(self, _args, _state, control, **_kw):
            if time.time() - started > args.max_hours * 3600:
                Watch.timed_out = True
                control.should_training_stop = True

    callbacks = [Watch()]
    if args.patience > 0 and args.max_steps < 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.patience))
    return callbacks, Watch


def training_arguments(torch, args: argparse.Namespace, out: Path, dtype, n_train: int):
    from transformers import TrainingArguments

    accepted = inspect.signature(TrainingArguments.__init__).parameters
    # Renamed between versions: pass whichever this version knows.
    eval_name = "eval_strategy" if "eval_strategy" in accepted else "evaluation_strategy"
    steps_per_epoch = math.ceil(n_train / (args.per_device_batch * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    opts = {
        "output_dir": str(out / "checkpoints"),
        "per_device_train_batch_size": args.per_device_batch,
        "per_device_eval_batch_size": args.per_device_batch,
        "gradient_accumulation_steps": args.grad_accum,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, round(args.warmup_ratio * total_steps)),
        "weight_decay": args.weight_decay,
        "optim": "adamw_torch",
        "fp16": dtype == torch.float16 and torch.cuda.is_available(),
        "bf16": dtype == torch.bfloat16 and torch.cuda.is_available(),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "activation_checkpointing": True,  # transformers 5 name; the line above is its 4.x name
        "activation_checkpointing_kwargs": {"use_reentrant": False},
        "dataloader_pin_memory": torch.cuda.is_available(),
        "logging_steps": 5,
        "save_steps": args.eval_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
        "disable_tqdm": True,
        "seed": args.seed,
        "data_seed": args.seed,
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "dataloader_num_workers": 0,
        eval_name: "steps",
        "save_strategy": "steps",
        "eval_steps": args.eval_steps,
        "eval_on_start": True,  # the loss of the untrained model, to compare with
    }
    if "activation_checkpointing" in accepted:  # never pass both names: the old one only warns
        opts.pop("gradient_checkpointing"), opts.pop("gradient_checkpointing_kwargs")
    return TrainingArguments(**{k: v for k, v in opts.items() if k in accepted})


def run(args: argparse.Namespace) -> int:
    started = time.time()
    data_dir = find_data_dir(args.data, args.train_file)
    out = output_dir(args.output)
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        fail(
            f"cannot create the output folder {out} ({exc.strerror}). On Kaggle only "
            "/kaggle/working is writable: use --output /kaggle/working/run"
        )
    log(f"data: {data_dir} | output: {out}")

    model_id = args.model
    if model_id == "auto":
        local = find_local_model()
        model_id = str(local) if local else BASE_MODEL
        log(f"model: {'attached Kaggle model ' + model_id if local else 'Hub ' + model_id}")

    import torch
    from transformers import AutoTokenizer

    cache = cache_dir()
    tok_kwargs = {"cache_dir": str(cache)} if cache else {}
    tok = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not tok.is_fast:
        fail("a fast tokenizer is required (offset mapping)")

    for name in (args.train_file, args.val_file):
        if not (data_dir / name).is_file():
            fail(f"{data_dir / name} not found")
    train_rows = read_rows(data_dir / args.train_file, args.max_train)
    val_rows = read_rows(data_dir / args.val_file, args.max_eval)
    check_template(tok, train_rows)
    train = encode_all(tok, train_rows, args.max_len)
    val = encode_all(tok, val_rows, args.max_len)
    stats = {"train": describe("train", train), "validation": describe("validation", val)}
    digests = {name: sha256(data_dir / name) for name in (args.train_file, args.val_file)}
    manifest = data_dir / "manifest.json"
    dataset_info = {}
    if manifest.is_file():
        meta = json.loads(manifest.read_text())
        signoff = meta.get("policy_signoff") or {}
        dataset_info = {
            "version": meta.get("version"),
            "training_ready": signoff.get("training_ready"),
            "pending_policies": signoff.get("pending_ids"),
        }
        if signoff.get("training_ready") is not True:  # absent counts as not signed off
            if args.smoke or args.check_data:
                log(
                    "WARNING: the labelling policies are not all signed off "
                    f"(pending: {signoff.get('pending_ids')}): this package is good for the "
                    "smoke test only"
                )
            else:
                fail(
                    "manifest.json says the labelling policies are not all signed off "
                    f"(pending: {signoff.get('pending_ids')}): a real run is refused "
                    "(the smoke test is still allowed)"
                )
    if args.check_data:
        (out / "data_check.json").write_text(
            json.dumps({"stats": stats, "sha256": digests}, indent=2)
        )
        log("data check passed")
        return 0

    dtype = pick_dtype(torch, args.compute_dtype)
    env = environment(torch, args)
    log(f"environment: {json.dumps({k: v for k, v in env.items() if k != 'args'})}")
    if torch.cuda.is_available() and env["gpu"]["capability"] < "7.0" and not args.no_4bit:
        log("WARNING: this GPU is older than a T4; bitsandbytes 4-bit may not work. Prefer a T4.")
    if args.no_4bit is False and not torch.cuda.is_available():
        fail(
            "no GPU is visible. On Kaggle: Session options > Accelerator > GPU T4 (needs a verified phone)"
        )

    steps_per_epoch = math.ceil(len(train) / (args.per_device_batch * args.grad_accum))
    log(
        f"{len(train)} training examples, effective batch {args.per_device_batch * args.grad_accum}, "
        f"{steps_per_epoch} steps per epoch"
    )

    torch.manual_seed(args.seed)
    model = load_model(torch, args, model_id, dtype, cache)
    model, trainable = add_lora(torch, model, args)

    from transformers import Trainer

    callbacks, watch = make_callbacks(torch, args, started)
    trainer = Trainer(
        model=model,
        args=training_arguments(torch, args, out, dtype, len(train)),
        train_dataset=ListDataset(train),
        eval_dataset=ListDataset(val),
        data_collator=Collator(tok.pad_token_id),
        callbacks=callbacks,
    )
    try:  # our callback prints every log line already; the default printer would repeat it
        from transformers.trainer_callback import PrinterCallback

        trainer.remove_callback(PrinterCallback)
    except ImportError:
        pass
    log("training starts")
    result = trainer.train()
    if watch.diverged:
        fail("the loss became NaN/inf. Try --compute-dtype bf16 (slow on a T4) or a lower --lr")
    if args.smoke:
        per_step = result.metrics.get("train_runtime", 0.0) / max(1, trainer.state.global_step)
        batch = args.per_device_batch * args.grad_accum
        full_steps = math.ceil(len(train) / batch) * 3
        with (data_dir / args.val_file).open(encoding="utf-8") as handle:
            full_val = sum(1 for line in handle if line.strip())
        n_evals = full_steps // 50 + 1
        eval_cost = (
            n_evals * (full_val / batch) * per_step / 3
        )  # forward only: about a third of a step
        log(
            f"projection of a 3-epoch run: about {(full_steps * per_step + eval_cost) / 60:.0f} min "
            f"({full_steps} steps x {per_step:.1f} s + {n_evals} evaluations); a rough estimate that "
            "includes the first, slower steps"
        )

    history = trainer.state.log_history
    evals = [h for h in history if "eval_loss" in h]
    final_eval = trainer.evaluate()
    adapter = out / "adapter"
    trainer.model.save_pretrained(adapter)
    log(f"adapter saved to {adapter}")

    gen = generate_check(torch, trainer.model, tok, val_rows, min(args.gen_eval, len(val_rows)))
    summary = {
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_minutes": round((time.time() - started) / 60, 1),
        "base_model": model_id,
        "dataset": dataset_info,
        "sha256": digests,
        "stats": stats,
        "trainable_parameters": trainable,
        "steps": trainer.state.global_step,
        "epochs_done": round(trainer.state.epoch or 0.0, 2),
        "stopped_by_time_limit": watch.timed_out,
        "train_loss_mean": round(result.training_loss, 5),
        "eval_loss_first": evals[0]["eval_loss"] if evals else None,
        "eval_loss_best": trainer.state.best_metric,
        "eval_loss_final_adapter": final_eval.get("eval_loss"),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if torch.cuda.is_available()
        else None,
        "generation_check": gen,
        "environment": env,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "log_history.json").write_text(json.dumps(history, indent=1))
    if not args.keep_checkpoints:
        shutil.rmtree(out / "checkpoints", ignore_errors=True)
    (out / "RUN_OK").write_text("ok\n")
    log(
        f"done in {summary['wall_minutes']} min; eval loss {summary['eval_loss_first']} -> "
        f"{summary['eval_loss_best']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
