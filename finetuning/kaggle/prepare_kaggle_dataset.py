"""Build the folder to upload as a (private) Kaggle dataset.

    python finetuning/kaggle/prepare_kaggle_dataset.py --owner <your-kaggle-username>

The folder holds only what training needs: the training and validation files (with and without the
labelling-policy examples) and the manifest. The test set, the audit files and the real-failure
regression set are *never* copied: what is not on the training platform cannot leak into a run.
Every copied file is checked against the SHA-256 recorded in the manifest, and against the freeze
record (finetuning/dataset_freeze.json) when this version of the dataset is frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO / "data" / "finetuning" / "v0.2.1"
DEFAULT_OUTPUT = REPO / "data" / "finetuning" / "kaggle_upload" / "coalitiontravel-finetuning-v021"
SLUG = "coalitiontravel-finetuning-v021"
FREEZE = REPO / "finetuning" / "dataset_freeze.json"

SHIPPED = (
    "train.jsonl",
    "validation.jsonl",
    "train_no_policy.jsonl",
    "validation_no_policy.jsonl",
    "manifest.json",
)
FORBIDDEN_MARKERS = ("test", "audit", "regression", "eval_")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(source: Path, output: Path, owner: str, smoke_only: bool = False) -> list[str]:
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    signoff = manifest.get("policy_signoff", {})
    ready = bool(signoff.get("training_ready"))
    if not ready and not smoke_only:
        raise SystemExit(
            f"refused: the dataset is not training-ready ({signoff.get('pending', '?')} labelling "
            f"policies pending: {signoff.get('pending_ids')}). See finetuning/policy_decisions.json. "
            "Use --smoke-only to build a package for the Kaggle smoke test only."
        )
    for name in SHIPPED:
        if any(marker in name for marker in FORBIDDEN_MARKERS):
            raise SystemExit(f"internal error: {name} must not be shipped")
    version = manifest["version"]
    frozen = json.loads(FREEZE.read_text(encoding="utf-8")) if FREEZE.is_file() else None
    if frozen and frozen["version"] != version:
        frozen = None  # the freeze record is about another version

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    lines: list[str] = []
    for name in SHIPPED:
        shutil.copy2(source / name, output / name)
        digest = sha256(output / name)
        expected = manifest["files"].get(name)
        if name != "manifest.json" and expected != digest:
            raise SystemExit(f"{name}: sha256 {digest} differs from the manifest ({expected})")
        if frozen and name in frozen["files"] and frozen["files"][name] != digest:
            raise SystemExit(
                f"{name}: sha256 {digest} differs from the freeze of version {version} "
                f"({frozen['files'][name]}): a frozen dataset must not change"
            )
        lines.append(f"{digest}  {name}")
    (output / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    metadata = {
        "title": f"CoalitionTravel fine-tuning v{version}" + ("" if ready else " (smoke only)"),
        "id": f"{owner}/{SLUG}{'' if ready else '-smoke'}",
        "licenses": [{"name": "other"}],
    }
    (output / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if not ready:
        (output / "SMOKE_ONLY.txt").write_text(
            "Built from a dataset whose labelling policies are not all signed off.\n"
            "Good for the Kaggle smoke test (memory, speed, toolchain); a real run refuses it.\n",
            encoding="utf-8",
        )
    status = (
        f"frozen on {frozen['frozen_on']}: the data files never change" if frozen else "not frozen"
    )
    (output / "README.md").write_text(
        f"# CoalitionTravel fine-tuning dataset v{version}\n\n"
        f"Version {version} ({status}); it supersedes {manifest.get('supersedes', 'nothing')}.\n\n"
        "Synthetic, template-generated training data for structured travel-request extraction "
        "(chat `messages`: system / user / assistant, assistant = compact JSON).\n\n"
        "- `train.jsonl` (1,250) and `validation.jsonl` (150): used by `train_qlora.py`.\n"
        "- `*_no_policy.jsonl`: the same without the examples that depend on a labelling policy "
        "(ablation).\n- `manifest.json`: provenance, hashes and sign-off state; `SHA256SUMS`: file hashes.\n\n"
        "The held-out test set is deliberately not included.\n",
        encoding="utf-8",
    )

    shipped = sorted(p.name for p in output.iterdir())
    leaked = [n for n in shipped if n.endswith(".jsonl") and any(m in n for m in FORBIDDEN_MARKERS)]
    if leaked:
        raise SystemExit(f"refused: forbidden file in the package: {leaked}")
    return shipped


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--owner", default="YOUR_KAGGLE_USERNAME", help="Kaggle username (for the dataset id)"
    )
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument(
        "--smoke-only",
        action="store_true",
        help="allow a dataset whose policies are not all signed off (the real run still refuses it)",
    )
    args = p.parse_args(argv)
    files = build(args.source, args.output, args.owner, args.smoke_only)
    size = sum((args.output / n).stat().st_size for n in files)
    print(f"package ready: {args.output}")
    for name in files:
        print(f"  {name:32s} {(args.output / name).stat().st_size:>10,} bytes")
    print(f"  total {size / 1e6:.1f} MB; upload the folder content as a PRIVATE Kaggle dataset")
    return 0


if __name__ == "__main__":
    sys.exit(main())
