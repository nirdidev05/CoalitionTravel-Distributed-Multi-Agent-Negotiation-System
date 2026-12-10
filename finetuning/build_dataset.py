"""Build and verify the CoalitionTravel extraction fine-tuning dataset.

    python finetuning/build_dataset.py            # build data/finetuning/v0.2.1 (all gates)
    python finetuning/build_dataset.py --check    # rebuild in memory, compare with what is on disk
    python finetuning/build_dataset.py --freeze   # --check, then record the data files' hashes

A frozen version (finetuning/dataset_freeze.json) can no longer change: once the baseline and the
runs are measured on it, ``--check`` fails if the generator would write different data files.

The build is deterministic and offline: no model is called. Every example is re-checked
against its own text by independent gates, and the gates themselves are tested with
deliberately corrupted examples (mutation self-test).
"""

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ftbuild.builder import build_all
from ftbuild.checks import selftest, verify_dataset
from ftbuild.contract import ROOT
from ftbuild.export import SUPERSEDES, VERSION, load_decisions, signoff, write_all
from ftbuild.sweep import decimal_probe, policy_sweep

DEFAULT_OUTPUT = ROOT / "data" / "finetuning" / f"v{VERSION}"
FREEZE = HERE / "dataset_freeze.json"


def fingerprint(data) -> str:
    payload = {s: [(ex.text, ex.assistant) for ex in examples] for s, examples in data.items()}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def load_freeze(path: Path = FREEZE) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def data_files(files: dict[str, str]) -> dict[str, str]:
    """The files a freeze covers: the data itself, not the reports around it."""
    return {name: digest for name, digest in sorted(files.items()) if name.endswith(".jsonl")}


def frozen_drift(frozen: dict | None, files: dict[str, str]) -> list[str]:
    """Data files that differ from the freeze of this version (empty: no freeze or no drift)."""
    if not frozen or frozen.get("version") != VERSION:
        return []
    return sorted(name for name, digest in frozen["files"].items() if files.get(name) != digest)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="compare with the files on disk")
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="after --check, record the hashes of the data files: this version can no longer change",
    )
    parser.add_argument(
        "--require-signoff",
        action="store_true",
        help="exit with code 3 while a labelling policy is still pending (use before training)",
    )
    args = parser.parse_args(argv)

    data, stats = build_all()
    again, _ = build_all()
    if fingerprint(data) != fingerprint(again):
        print("FAIL: the build is not deterministic", file=sys.stderr)
        return 1
    gate = verify_dataset(data, ROOT)
    mutants = selftest(data, ROOT)
    sizes = {split: len(examples) for split, examples in data.items()}
    print(f"examples: {sizes}  deterministic: yes  retries: {sum(stats['unsatisfied'].values())}")
    print(f"gates: {len(gate['errors'])} errors, {len(gate['warnings'])} warnings")
    print(f"mutation self-test: {mutants['caught']}/{mutants['mutants']} corrupted examples caught")
    for message in [*gate["errors"], *gate["warnings"]][:30]:
        print(f"  - {message}", file=sys.stderr)
    sweep, probe = policy_sweep(data), decimal_probe()
    mutants["policy_sweep"], mutants["decimal_probe"] = sweep, probe
    print(
        f"policy sweep: {sweep['detected']}/{sweep['corruptions']} corruptions detected over "
        f"{len(sweep['policies'])} policies; decimal probe: {probe['decimal_amounts_checked']} "
        f"amounts, {len(probe['problems'])} problems"
    )
    for message in [*sweep["failures"], *probe["problems"]][:20]:
        print(f"  - {message}", file=sys.stderr)
    if sweep["failures"] or probe["problems"]:
        return 1
    if gate["errors"] or mutants["caught"] != mutants["mutants"]:
        return 1
    state = signoff(load_decisions())
    print(
        f"policy sign-off: {state['accepted']} accepted, {state['pending']} pending -> "
        f"training {'READY' if state['training_ready'] else 'NOT READY'}"
    )
    if args.require_signoff and not state["training_ready"]:
        print(f"FAIL: pending policies: {', '.join(state['pending_ids'])}", file=sys.stderr)
        return 3
    if args.check or args.freeze:
        with tempfile.TemporaryDirectory() as scratch:
            fresh = write_all(data, gate, mutants, Path(scratch))
        disk = args.output / "manifest.json"
        if not disk.exists():
            print(f"FAIL: {disk} does not exist", file=sys.stderr)
            return 1
        committed = json.loads(disk.read_text(encoding="utf-8"))
        different = sorted(n for n, h in fresh["files"].items() if committed["files"].get(n) != h)
        if different:
            print(f"FAIL: files differ from the generator: {different}", file=sys.stderr)
            return 1
        print(f"OK: {len(fresh['files'])} files identical to the generator output")
        frozen = load_freeze()
        drift = frozen_drift(frozen, fresh["files"])
        if drift:
            print(
                f"FAIL: version {VERSION} is frozen ({FREEZE.name}, {frozen['frozen_on']}) but the "
                f"generator now writes different data files: {drift}. Change the version "
                "(ftbuild/export.py) to change the data.",
                file=sys.stderr,
            )
            return 1
        if frozen and frozen.get("version") == VERSION:
            print(
                f"OK: the {len(frozen['files'])} data files match the freeze of {frozen['frozen_on']}"
            )
        elif args.freeze:
            if not state["training_ready"]:
                print("FAIL: refusing to freeze a dataset with pending policies", file=sys.stderr)
                return 3
            record = {
                "version": VERSION,
                "supersedes": SUPERSEDES,
                "frozen_on": date.today().isoformat(),
                "rule": (
                    "The data files of this version never change. Any change to the dataset is a new "
                    "version number (ftbuild/export.py), a new baseline and a new training run."
                ),
                "system_prompt_sha256": fresh["production_contract"]["system_prompt_sha256"],
                "policy_signoff": {"accepted": state["accepted"], "pending": state["pending"]},
                "files": data_files(fresh["files"]),
            }
            FREEZE.write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"FROZEN: {len(record['files'])} data files recorded in {FREEZE.name}")
        return 0
    manifest = write_all(data, gate, mutants, args.output)
    print(f"wrote {len(manifest['files'])} files to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
