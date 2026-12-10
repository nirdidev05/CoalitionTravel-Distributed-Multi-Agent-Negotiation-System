"""Paired comparison of the base and the fine-tuned model, as pre-registered in EVALUATION_PROTOCOL.md.

    .venv/bin/python finetuning/compare_runs.py \\
        --dataset data/finetuning/v0.2.1/eval_validation.jsonl \\
        --baseline finetuning/results/baseline_validation_v0.2.1_qwen2.5-7b_seed0.json \\
        --tuned finetuning/results/blocks_tuned_validation_v0.2.1_seed0 \\
        [--control DIR] [--pinned DIR] [--real9-base DIR] [--real9-tuned DIR] \\
        --out finetuning/results/comparison_validation_v0.2.1

A run is either an evaluator result file or a work directory of ``eval_blocks.py`` (blocks merged,
transport errors replaced by their replay). The script applies the decision rules R1 to R5 and the
controls X1 and X2 of the protocol mechanically and reports the numbers; it decides nothing else. Scoring
reuses the evaluator's own ``score_extractions``, so "exact" means exactly what the evaluator means.
It writes ``<out>.json`` (every number) and ``<out>.md`` (the readable report).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from math import ceil, comb, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
APPLICATION = ROOT / "Multi-Agent" / "coalition_travel" / "application"
BOOTSTRAP_RESAMPLES = 10_000
EXACT_FLOOR = (80, 100)  # R1: tuned exact-match rate >= 0.80
FIELD_DROP = 0.02  # R2: no field may lose more than this against the base


# --- statistics (pure Python) --------------------------------------------------------------------


def mcnemar_exact(base_only: int, tuned_only: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = base_only + tuned_only
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(base_only, tuned_only) + 1))
    return min(1.0, 2 * tail / 2**n)


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_difference(base: list[int], tuned: list[int], seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of mean(tuned) - mean(base), resampling the pairs."""
    rng = random.Random(seed)
    n = len(base)
    differences = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        picked = rng.choices(range(n), k=n)
        differences.append(sum(tuned[i] - base[i] for i in picked) / n)
    differences.sort()
    return differences[int(0.025 * BOOTSTRAP_RESAMPLES)], differences[
        int(0.975 * BOOTSTRAP_RESAMPLES) - 1
    ]


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    ordered = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.0
    for rank, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * pvalues[name]))
        adjusted[name] = running
    return adjusted


def paired(base: list[int], tuned: list[int]) -> dict:
    """Counts and exact McNemar test for two lists of 0/1 outcomes on the same examples."""
    base_only = sum(a and not b for a, b in zip(base, tuned))
    tuned_only = sum(b and not a for a, b in zip(base, tuned))
    n = len(base)
    return {
        "n": n,
        "base": sum(base),
        "tuned": sum(tuned),
        "base_only": base_only,
        "tuned_only": tuned_only,
        "difference": (sum(tuned) - sum(base)) / n if n else 0.0,
        "mcnemar_p": mcnemar_exact(base_only, tuned_only),
    }


# --- runs ----------------------------------------------------------------------------------------


@dataclass
class Run:
    label: str
    model: str
    digest: str | None
    examples: dict[str, dict]
    errors: dict[str, str]
    replayed: list[str] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    blocks_done: int | None = None
    blocks_total: int | None = None


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate_problems(data: dict, name: str) -> list[str]:
    """Recompute the evaluator's own aggregates from its examples; any difference is a bug somewhere."""
    n = len(data["examples"])
    exact, fields = 0, Counter()
    for example in data["examples"]:
        scored = score_one(example["expected"], example["actual"], example["actual_status"])
        exact += scored.exact
        fields.update(scored.fields)
    problems = []
    if abs(exact / n - data["request_exact_match"]) > 1e-9:
        problems.append(f"{name}: request_exact_match")
    problems += [
        f"{name}: {field_name}"
        for field_name, value in data["field_exact_match"].items()
        if abs(fields[field_name] / n - value) > 1e-9
    ]
    return problems


def load_run(path: Path, label: str) -> Run:
    if path.is_file():
        data = read_json(path)
        configuration = data["run"]["configuration"]
        mismatches = aggregate_problems(data, path.name)
        return Run(
            label=label,
            model=configuration["model"],
            digest=configuration.get("model_digest"),
            examples={e["id"]: e for e in data["examples"]},
            errors={e["id"]: e["error"] for e in data["errors"]},
            provenance={
                "file": str(path),
                "sha256": sha256_of(path),
                "recorded_at_utc": data["run"]["recorded_at_utc"],
                "dataset_sha256": data["run"]["dataset"]["sha256"],
                "prompt_version": configuration["prompt_version"],
                "schema_transport": configuration["schema_transport"],
                "inference_parameters": configuration["inference_parameters"],
                "timeout_seconds": configuration["timeout_seconds"],
                "aggregates_recomputed": {"files": 1, "mismatches": mismatches},
            },
        )
    manifest = read_json(path / "manifest.json")
    examples, errors, mismatches, checked = {}, {}, [], 0
    for block in manifest["blocks"]:
        if block["status"] != "done":
            continue
        data = read_json(path / block["output"])
        mismatches += aggregate_problems(data, block["output"])
        checked += 1
        examples.update({e["id"]: e for e in data["examples"]})
        errors.update({e["id"]: e["error"] for e in data["errors"]})
    for example_id, retry in manifest["retries"].items():
        data = read_json(path / retry["output"])
        examples[example_id] = data["examples"][0]
        errors.pop(example_id, None)
        errors.update({e["id"]: e["error"] for e in data["errors"]})
    return Run(
        label=label,
        model=manifest["model"],
        digest=manifest["model_digest"],
        examples=examples,
        errors=errors,
        replayed=sorted(manifest["retries"]),
        provenance={
            "directory": str(path),
            "manifest_sha256": sha256_of(path / "manifest.json"),
            "protocol_sha256": manifest["protocol"]["sha256"],
            "ollama_version": manifest["ollama_version"],
            "created_at_utc": manifest["created_at_utc"],
            "dataset_sha256": manifest["dataset"]["sha256"],
            "options": manifest["options"],
            "aggregates_recomputed": {"files": checked, "mismatches": mismatches},
        },
        blocks_done=sum(b["status"] == "done" for b in manifest["blocks"]),
        blocks_total=len(manifest["blocks"]),
    )


# --- scoring (the evaluator's own definitions) ---------------------------------------------------


@dataclass
class Scored:
    exact: int
    fields: dict[str, int]
    profile_exact: int
    status: str


def score_one(expected: dict, actual: dict | None, status: str, ground=None) -> Scored:
    from coalition_travel.application.evaluation import score_extractions
    from coalition_travel.application.request_contracts import TravelRequestDraft

    reference = TravelRequestDraft.model_validate(expected)
    prediction = None if actual is None else TravelRequestDraft.model_validate(actual)
    if ground is not None and prediction is not None:
        prediction, status = ground(prediction)
    scores = score_extractions([reference], [prediction])
    return Scored(
        exact=int(scores["request_exact_match"]),
        fields={name: int(value) for name, value in scores["field_exact_match"].items()},
        profile_exact=int(scores["profile_exact_match"]),
        status=status,
    )


def grounder(record: dict):
    """The production grounding layer, applied offline to a raw prediction (conditions A and B)."""
    from coalition_travel.application.clarification import ground_draft
    from coalition_travel.application.request_understanding import (
        validate_request_draft,
        with_indicative_cap,
    )

    reference_date = date.fromisoformat(record["reference_date"])

    def apply(prediction):
        grounded = ground_draft(prediction, record["text"], reference_date)
        status = validate_request_draft(with_indicative_cap(grounded), reference_date).status
        return grounded, status

    return apply


def score_run(run: Run, records: list[dict], grounded: bool = False) -> dict[str, Scored]:
    scored = {}
    for record in records:
        example = run.examples.get(record["id"])
        if example is None:
            continue
        ground = grounder(record) if grounded else None
        scored[record["id"]] = score_one(
            example["expected"], example["actual"], example["actual_status"], ground
        )
    return scored


def travellers_outcome(expected, actual) -> str:
    if actual is None:
        return "failed"
    if expected is None:
        return "invented" if actual["travellers"] is not None else "correct"
    if actual["travellers"] is None:
        return "omitted"
    return "correct" if actual["travellers"] == expected else "wrong"


def family(case_type: str) -> str:
    return case_type.split("_")[0]


# --- the comparison ------------------------------------------------------------------------------


def compare(base_scores, tuned_scores, ids, fields) -> dict:
    """Primary, per-field and status comparison on the examples both runs have."""
    exact_base = [base_scores[i].exact for i in ids]
    exact_tuned = [tuned_scores[i].exact for i in ids]
    primary = paired(exact_base, exact_tuned)
    primary["base_wilson"] = wilson(primary["base"], len(ids))
    primary["tuned_wilson"] = wilson(primary["tuned"], len(ids))
    primary["difference_ci95"] = bootstrap_difference(exact_base, exact_tuned)
    per_field = {
        name: paired(
            [base_scores[i].fields[name] for i in ids], [tuned_scores[i].fields[name] for i in ids]
        )
        for name in fields
    }
    adjusted = holm({name: row["mcnemar_p"] for name, row in per_field.items()})
    for name, row in per_field.items():
        row["holm_p"] = adjusted[name]
    return {
        "primary": primary,
        "per_field": per_field,
        "profile_exact": paired(
            [base_scores[i].profile_exact for i in ids],
            [tuned_scores[i].profile_exact for i in ids],
        ),
        "status": {
            "base": sum(base_scores[i].status == e for i, e in ids.items()),
            "tuned": sum(tuned_scores[i].status == e for i, e in ids.items()),
            "n": len(ids),
            "false_clarification_base": sum(
                e == "ready" and base_scores[i].status == "needs_clarification"
                for i, e in ids.items()
            ),
            "false_clarification_tuned": sum(
                e == "ready" and tuned_scores[i].status == "needs_clarification"
                for i, e in ids.items()
            ),
            "expected_ready": sum(e == "ready" for e in ids.values()),
        },
    }


def draft_differences(run_a: Run, run_b: Run, ids: list[str]) -> list[dict]:
    """Examples whose raw draft (or failure) differs between two runs, with the fields that differ."""
    differing = []
    for example_id in ids:
        a, b = run_a.examples.get(example_id), run_b.examples.get(example_id)
        if a is None or b is None:
            continue
        if a["actual"] == b["actual"] and run_a.errors.get(example_id) == run_b.errors.get(
            example_id
        ):
            continue
        keys = sorted(set(a["actual"] or {}) | set(b["actual"] or {}))
        fields = [k for k in keys if (a["actual"] or {}).get(k) != (b["actual"] or {}).get(k)]
        differing.append(
            {
                "id": example_id,
                "fields": fields or ["(failure differs)"],
                "error_a": run_a.errors.get(example_id),
                "error_b": run_b.errors.get(example_id),
            }
        )
    return differing


def build(args: argparse.Namespace) -> dict:
    records = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {r["id"]: r for r in records}
    base = load_run(args.baseline, "base")
    tuned = load_run(args.tuned, "tuned")
    ids = {
        r["id"]: r["expected_status"]
        for r in records
        if r["id"] in base.examples and r["id"] in tuned.examples
    }
    fields = list(next(iter(base.examples.values()))["expected"])
    report: dict = {
        "dataset": {
            "path": str(args.dataset),
            "sha256": sha256_of(args.dataset),
            "records": len(records),
        },
        "complete": len(ids) == len(records),
        "runs": {
            "base": base.provenance | {"model": base.model, "digest": base.digest},
            "tuned": tuned.provenance
            | {
                "model": tuned.model,
                "digest": tuned.digest,
                "blocks": f"{tuned.blocks_done}/{tuned.blocks_total}",
                "replayed": tuned.replayed,
            },
        },
        "examples_compared": len(ids),
    }
    base_raw, tuned_raw = score_run(base, records), score_run(tuned, records)
    raw = compare(base_raw, tuned_raw, ids, fields)
    report["raw"] = raw

    # failed calls
    report["failed_calls"] = {
        "base": dict(Counter(base.errors.values())),
        "tuned": dict(Counter(tuned.errors.values())),
    }
    # head-count outcomes (S6)
    outcomes = {}
    for label, run in (("base", base), ("tuned", tuned)):
        counts = Counter(
            travellers_outcome(run.examples[i]["expected"]["travellers"], run.examples[i]["actual"])
            for i in ids
        )
        outcomes[label] = {
            k: counts.get(k, 0) for k in ("correct", "omitted", "invented", "wrong", "failed")
        }
    report["travellers"] = outcomes

    # families (S4)
    families = defaultdict(lambda: {"n": 0, "base": 0, "tuned": 0})
    for i in ids:
        row = families[family(by_id[i]["case_type"])]
        row["n"] += 1
        row["base"] += base_raw[i].exact
        row["tuned"] += tuned_raw[i].exact
    report["families"] = {
        name: row | {"tuned_wilson": wilson(row["tuned"], row["n"])}
        for name, row in sorted(families.items())
    }

    # grounded conditions (S5)
    base_grounded, tuned_grounded = score_run(base, records, True), score_run(tuned, records, True)
    report["grounded"] = compare(base_grounded, tuned_grounded, ids, fields)
    report["grounded"]["code_sha256"] = {
        name: sha256_of(APPLICATION / name)
        for name in ("clarification.py", "head_count.py")
        if (APPLICATION / name).is_file()
    }
    report["grounding_effect"] = {
        label: paired([raw_scores[i].exact for i in ids], [grounded_scores[i].exact for i in ids])
        for label, raw_scores, grounded_scores in (
            ("base", base_raw, base_grounded),
            ("tuned", tuned_raw, tuned_grounded),
        )
    }

    # latency (S7)
    report["latency_ms"] = {
        label: {
            "median": statistics.median(e["latency_ms"] for e in run.examples.values()),
            "p95": sorted(e["latency_ms"] for e in run.examples.values())[
                ceil(0.95 * len(run.examples)) - 1
            ],
        }
        for label, run in (("base", base), ("tuned", tuned))
    }

    # failures of the tuned model, for the reader
    report["tuned_failures"] = []
    for record in records:
        i = record["id"]
        if i not in tuned_raw or tuned_raw[i].exact:
            continue
        actual = tuned.examples[i]["actual"]
        wrong = [name for name, ok in tuned_raw[i].fields.items() if not ok]
        report["tuned_failures"].append(
            {
                "id": i,
                "case_type": record["case_type"],
                "error": tuned.errors.get(i),
                "wrong_fields": {
                    name: {
                        "expected": record["expected"].get(name),
                        "actual": None if actual is None else actual.get(name),
                    }
                    for name in wrong
                },
            }
        )

    report["integrity"] = {
        "base": base.provenance["aggregates_recomputed"],
        "tuned": tuned.provenance["aggregates_recomputed"],
    }
    report["decision"] = decide(report, args)
    report["controls"] = controls(args, ids, base, tuned)
    return report


def decide(report: dict, args: argparse.Namespace) -> dict:
    """R1 to R5 of the protocol, applied mechanically."""
    primary, n = report["raw"]["primary"], report["examples_compared"]
    allowed = int(FIELD_DROP * n + 1e-9)
    drops = {name: row["base"] - row["tuned"] for name, row in report["raw"]["per_field"].items()}
    worst = max(drops, key=drops.get)
    decision = {
        "R1": {
            "tuned_exact": primary["tuned"],
            "n": n,
            "floor": "0.80",
            "mcnemar_p": primary["mcnemar_p"],
            "difference_ci95": primary["difference_ci95"],
            "ok": primary["tuned"] * EXACT_FLOOR[1] >= EXACT_FLOOR[0] * n
            and primary["mcnemar_p"] < 0.05
            and primary["tuned_only"] > primary["base_only"]
            and primary["difference_ci95"][0] > 0,
        },
        "R2": {
            "worst_field": worst,
            "worst_drop_examples": drops[worst],
            "allowed": allowed,
            "ok": drops[worst] <= allowed,
        },
        "R3": {
            "tuned_failed": sum(report["failed_calls"]["tuned"].values()),
            "base_failed": sum(report["failed_calls"]["base"].values()),
            "ok": sum(report["failed_calls"]["tuned"].values())
            <= sum(report["failed_calls"]["base"].values()),
        },
        "R5": {
            "tuned": report["travellers"]["tuned"]["invented"]
            + report["travellers"]["tuned"]["wrong"],
            "base": report["travellers"]["base"]["invented"]
            + report["travellers"]["base"]["wrong"],
        },
        "R4": None,
    }
    decision["R5"]["ok"] = decision["R5"]["tuned"] <= decision["R5"]["base"]
    if args.real9_base and args.real9_tuned:
        decision["R4"] = real_cases(args)
    return decision


def real_cases(args: argparse.Namespace) -> dict:
    base, tuned = load_run(args.real9_base, "base"), load_run(args.real9_tuned, "tuned")
    cases = {}
    for example_id, example in base.examples.items():
        other = tuned.examples[example_id]
        a = score_one(example["expected"], example["actual"], example["actual_status"])
        b = score_one(other["expected"], other["actual"], other["actual_status"])
        cases[example_id] = {
            "base_correct_fields": sum(a.fields.values()),
            "tuned_correct_fields": sum(b.fields.values()),
            "base_exact": a.exact,
            "tuned_exact": b.exact,
            "base_error": base.errors.get(example_id),
            "tuned_error": tuned.errors.get(example_id),
        }
    regressions = [
        i for i, c in cases.items() if c["tuned_correct_fields"] < c["base_correct_fields"]
    ]
    return {
        "cases": cases,
        "regressions": regressions,
        "base_exact": sum(c["base_exact"] for c in cases.values()),
        "tuned_exact": sum(c["tuned_exact"] for c in cases.values()),
        "ok": not regressions,
    }


def controls(args: argparse.Namespace, ids, base: Run, tuned: Run) -> dict:
    result = {}
    if args.control:
        control = load_run(args.control, "base (control)")
        shared = [i for i in ids if i in control.examples]
        differing = draft_differences(base, control, shared)
        result["X2"] = {
            "examples": len(shared),
            "different": differing,
            "failure_reproduced": all(
                control.errors.get(i) == base.errors.get(i) for i in shared if i in base.errors
            ),
            "model_digest_control": control.digest,
            "ok": len(differing) <= 2
            and all(
                control.errors.get(i) == base.errors.get(i) for i in shared if i in base.errors
            ),
        }
    if args.pinned:
        pinned = load_run(args.pinned, "tuned (pinned sampling)")
        shared = [i for i in ids if i in pinned.examples]
        differing = draft_differences(tuned, pinned, shared)
        result["X1"] = {
            "examples": len(shared),
            "different": differing,
            "model_digest_pinned": pinned.digest,
            "ok": not differing,
        }
    return result


# --- readable report -----------------------------------------------------------------------------


def comma(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def pvalue(p: float) -> str:
    return "< 0,0001" if p < 1e-4 else comma(p, 4)


def verdict(ok: bool | None) -> str:
    return "non mesuré" if ok is None else ("OUI" if ok else "NON")


def render(report: dict) -> str:
    raw, n = report["raw"], report["examples_compared"]
    primary, decision = raw["primary"], report["decision"]
    lines = ["# Comparaison appariée : modèle de base contre modèle ajusté", ""]
    if not report["complete"]:
        lines += [
            f"> **INCOMPLET : {n} exemples sur {report['dataset']['records']} sont comparés.**",
            "",
        ]
    base, tuned = report["runs"]["base"], report["runs"]["tuned"]
    lines += [
        (
            f"Jeu : `{report['dataset']['path']}` (SHA-256 `{report['dataset']['sha256'][:12]}…`), {n} exemples. "
            f"Base : `{base['model']}`. Ajusté : `{tuned['model']}` (digest `{(tuned['digest'] or '')[:12]}…`, "
            f"blocs {tuned['blocks']}, {len(tuned['replayed'])} exemple(s) rejoué(s)). "
            f"Protocole `{tuned.get('protocol_sha256', '?')[:12]}…`."
        ),
        "",
        "Intégrité : les agrégats écrits par l'évaluateur sont retrouvés à l'identique à partir des exemples "
        + (
            "dans tous les fichiers ("
            + f"base {report['integrity']['base']['files']}, ajusté {report['integrity']['tuned']['files']})."
            if not (
                report["integrity"]["base"]["mismatches"]
                or report["integrity"]["tuned"]["mismatches"]
            )
            else "**NON : écarts "
            + ", ".join(
                report["integrity"]["base"]["mismatches"]
                + report["integrity"]["tuned"]["mismatches"]
            )
            + ".**"
        ),
        "",
        "## 1. Mesure principale : réponse entièrement juste (15 champs)",
        "",
        "| | Exacts | Taux | Wilson 95 % |",
        "|---|---:|---:|---|",
        f"| Base | {primary['base']} / {n} | {comma(primary['base'] / n)} | {comma(primary['base_wilson'][0])} à {comma(primary['base_wilson'][1])} |",
        f"| Ajusté | {primary['tuned']} / {n} | {comma(primary['tuned'] / n)} | {comma(primary['tuned_wilson'][0])} à {comma(primary['tuned_wilson'][1])} |",
        "",
        (
            f"Paires discordantes : base seule juste **{primary['base_only']}**, ajusté seul juste **{primary['tuned_only']}**. "
            f"McNemar exact bilatéral : p = {pvalue(primary['mcnemar_p'])}. Différence (ajusté − base) = "
            f"{comma(primary['difference'])}, IC à 95 % par rééchantillonnage apparié : "
            f"{comma(primary['difference_ci95'][0])} à {comma(primary['difference_ci95'][1])}."
        ),
        "",
        "## 2. Règle de décision du protocole",
        "",
        "| | Critère | Valeur | Satisfait |",
        "|---|---|---|---|",
        f"| R1 | exact ajusté ≥ 0,80, p < 0,05, borne basse de l'IC > 0 | {decision['R1']['tuned_exact']} / {n} ; p = {pvalue(decision['R1']['mcnemar_p'])} ; borne basse {comma(decision['R1']['difference_ci95'][0])} | **{verdict(decision['R1']['ok'])}** |",
        f"| R2 | aucun champ ne perd plus de {decision['R2']['allowed']} exemples | pire : `{decision['R2']['worst_field']}` ({-decision['R2']['worst_drop_examples']:+d} exemples) | **{verdict(decision['R2']['ok'])}** |",
        f"| R3 | appels en échec ajusté ≤ base | {decision['R3']['tuned_failed']} contre {decision['R3']['base_failed']} | **{verdict(decision['R3']['ok'])}** |",
    ]
    r4 = decision["R4"]
    lines.append(
        "| R4 | aucun des 9 cas réels ne régresse | "
        + (
            "non mesuré"
            if r4 is None
            else f"régressions : {', '.join(r4['regressions']) or 'aucune'} ; entièrement justes : base {r4['base_exact']}, ajusté {r4['tuned_exact']}"
        )
        + f" | **{verdict(None if r4 is None else r4['ok'])}** |"
    )
    lines += [
        f"| R5 | effectifs faux ou inventés, ajusté ≤ base | {decision['R5']['tuned']} contre {decision['R5']['base']} | **{verdict(decision['R5']['ok'])}** |",
        "",
        "Le protocole précise que R1 seul ne suffit pas : si un des autres critères échoue, le résultat est « justifié avec réserve » et se discute cas par cas.",
        "",
        "## 3. Champ par champ (extraction brute)",
        "",
        "| Champ | Base | Ajusté | Base seule juste | Ajusté seul juste | p McNemar | p Holm |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in raw["per_field"].items():
        lines.append(
            f"| `{name}` | {comma(row['base'] / n)} | {comma(row['tuned'] / n)} | {row['base_only']} | {row['tuned_only']} | {pvalue(row['mcnemar_p'])} | {pvalue(row['holm_p'])} |"
        )
    status = raw["status"]
    lines += [
        "",
        (
            f"Profils exacts : base {raw['profile_exact']['base']}, ajusté {raw['profile_exact']['tuned']} (sur {n}). "
            f"Statut exact : base {status['base']} / {n}, ajusté {status['tuned']} / {n}. "
            f"Fausses clarifications (attendu `ready`, prédit `needs_clarification`) : base {status['false_clarification_base']}, "
            f"ajusté {status['false_clarification_tuned']} sur {status['expected_ready']}."
        ),
        "",
        "## 4. Effectif de voyageurs",
        "",
        "| | Juste | Omis | Inventé | Faux | Échec d'appel |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in ("base", "tuned"):
        t = report["travellers"][label]
        lines.append(
            f"| {label} | {t['correct']} | {t['omitted']} | {t['invented']} | {t['wrong']} | {t['failed']} |"
        )
    lines += [
        "",
        f"Appels en échec : base {report['failed_calls']['base']}, ajusté {report['failed_calls']['tuned']}.",
        "",
        "## 5. Par famille de cas (descriptif)",
        "",
        "| Famille | Exemples | Base exacts | Ajusté exacts | Wilson 95 % de l'ajusté |",
        "|---|---:|---:|---:|---|",
    ]
    for name, row in report["families"].items():
        lines.append(
            f"| `{name}` | {row['n']} | {row['base']} | {row['tuned']} | {comma(row['tuned_wilson'][0])} à {comma(row['tuned_wilson'][1])} |"
        )
    grounded = report["grounded"]
    gp = grounded["primary"]
    effect = report["grounding_effect"]
    lines += [
        "",
        "## 6. Avec la couche d'ancrage de production (S5, calculé hors ligne)",
        "",
        (
            f"`ground_draft` appliqué aux sorties brutes. Base : {gp['base']} / {n} exacts (brut {effect['base']['base']}). "
            f"Ajusté : {gp['tuned']} / {n} (brut {effect['tuned']['base']}). Paires discordantes {gp['base_only']} / {gp['tuned_only']}, "
            f"McNemar p = {pvalue(gp['mcnemar_p'])}, différence {comma(gp['difference'])} "
            f"(IC 95 % {comma(gp['difference_ci95'][0])} à {comma(gp['difference_ci95'][1])}). "
            f"Statut exact : base {grounded['status']['base']}, ajusté {grounded['status']['tuned']}. "
            f"Code utilisé : {', '.join(f'`{k}` {v[:12]}…' for k, v in grounded['code_sha256'].items())}."
        ),
        "",
        "| Champ | Base ancrée | Ajusté ancré | p Holm |",
        "|---|---:|---:|---:|",
    ]
    for name, row in grounded["per_field"].items():
        lines.append(
            f"| `{name}` | {comma(row['base'] / n)} | {comma(row['tuned'] / n)} | {pvalue(row['holm_p'])} |"
        )
    lines += ["", "## 7. Contrôles de validité", ""]
    for key, title in (
        ("X2", "X2, reproductibilité du modèle de base (bloc 1)"),
        ("X1", "X1, échantillonnage fixé (bloc 1)"),
    ):
        control = report["controls"].get(key)
        if control is None:
            lines.append(f"- {title} : non mesuré.")
            continue
        different = (
            ", ".join(f"{d['id']} ({', '.join(d['fields'])})" for d in control["different"])
            or "aucun"
        )
        lines.append(
            f"- {title} : {control['examples']} exemples, brouillons différents : {different}. Règle respectée : **{verdict(control['ok'])}**."
        )
    lines += ["", "## 8. Cas réels (R4)", ""]
    if r4 is None:
        lines.append("Non mesurés.")
    else:
        lines += ["| Cas | Champs justes base | Champs justes ajusté |", "|---|---:|---:|"]
        for name, case in r4["cases"].items():
            lines.append(
                f"| `{name}` | {case['base_correct_fields']} / 15 | {case['tuned_correct_fields']} / 15 |"
            )
    lines += [
        "",
        f"## 9. Exemples non exacts du modèle ajusté ({len(report['tuned_failures'])})",
        "",
    ]
    for failure in report["tuned_failures"]:
        wrong = "; ".join(
            f"{name} : attendu {json.dumps(v['expected'], ensure_ascii=False)}, obtenu {json.dumps(v['actual'], ensure_ascii=False)}"
            for name, v in failure["wrong_fields"].items()
        )
        lines.append(
            f"- `{failure['id']}` ({failure['case_type']}){' [échec : ' + failure['error'] + ']' if failure['error'] else ''} : {wrong}"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--control", type=Path, help="base model replayed on block 1 (X2)")
    parser.add_argument(
        "--pinned", type=Path, help="tuned model with pinned sampling on block 1 (X1)"
    )
    parser.add_argument("--real9-base", type=Path)
    parser.add_argument("--real9-tuned", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="path without extension")
    args = parser.parse_args(argv)
    report = build(args)
    # append the extensions: with_suffix() would eat the ".1" of a name like comparison_v0.2.1
    json_path, markdown_path = Path(f"{args.out}.json"), Path(f"{args.out}.md")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render(report), encoding="utf-8")
    print(f"written {json_path} and {markdown_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
