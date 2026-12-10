"""Write the Ollama Modelfile of the fine-tuned model, copying the prompt format of ``qwen2.5:7b``.

Run it on the machine that has Ollama (the server must be running), next to the downloaded GGUF:

    python make_modelfile.py --gguf model-Q4_K_M.gguf --out Modelfile.finetuned
    ollama create qwen2.5-7b-coalition-s0 -f Modelfile.finetuned

The TEMPLATE, SYSTEM and PARAMETER lines are read from the base model through Ollama's own API, not
retyped: the fine-tuned model must be prompted exactly like the base model it is compared with.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import urllib.error
import urllib.request
from pathlib import Path


def show(host: str, model: str) -> dict:
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/show",
        json.dumps({"model": model}).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except urllib.error.URLError as exc:
        raise SystemExit(f"cannot reach Ollama at {host} ({exc.reason}); is the server running?")


def modelfile(info: dict, gguf: str, base: str) -> str:
    template = info.get("template") or ""
    if not template.strip():
        raise SystemExit(f"{base} exposes no template through /api/show: refusing to guess one")
    if '"""' in template:
        raise SystemExit("the template contains triple quotes: write the Modelfile by hand")
    lines = [
        f"# Prompt format copied from {base} by make_modelfile.py; weights from {gguf}",
        f"FROM {gguf}",
        f'TEMPLATE """{template}"""',
    ]
    system = (info.get("system") or "").strip()
    if system:
        lines.append(f'SYSTEM """{system}"""')
    for raw in (info.get("parameters") or "").splitlines():
        if not raw.strip():
            continue
        key, _, value = raw.strip().partition(" ")
        value = value.strip()
        lines.append(f"PARAMETER {key} {value}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--gguf", required=True, help="path of the fine-tuned GGUF, as seen from the Modelfile"
    )
    p.add_argument(
        "--base", default="qwen2.5:7b", help="Ollama model whose prompt format is copied"
    )
    p.add_argument("--out", default="Modelfile.finetuned")
    p.add_argument("--host", default="http://localhost:11434")
    args = p.parse_args(argv)
    text = modelfile(show(args.host, args.base), args.gguf, args.base)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"written {args.out}:")
    print(text)
    print("next:  ollama create <name> -f " + shlex.quote(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
