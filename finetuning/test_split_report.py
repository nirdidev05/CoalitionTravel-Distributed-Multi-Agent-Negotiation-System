"""Report on the frozen test split, as pre-registered in results/EVALUATION_PROTOCOL_TEST.md.

    .venv/bin/python finetuning/test_split_report.py \\
        --tuned finetuning/results/blocks_tuned_test_v0.2.1_seed0 \\
        [--base finetuning/results/blocks_base_test_v0.2.1_seed0] \\
        [--validation-tuned finetuning/results/blocks_tuned_validation_v0.2.1_seed0] \\
        --out finetuning/results/test_report_v0.2.1

It reads outputs only. It applies the confirmation criteria C1 to C5 mechanically (fixed before any output
was opened), on the 280 examples that no model had seen before; the 300 are reported next to them, never in
their place. Validation and test are two separate tables: the validation set was seen during development.
It decides nothing else and changes nothing: the verdict is the table.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_runs as cr  # noqa: E402  (the evaluator's own scoring and statistics)

ROOT = HERE.parent
FLOOR = (224, 280)  # C1: exact match >= 0.80 on the 280 unused examples
FIELD_DROP = 0.02  # C3
FAILED_CALLS_MAX = 0.02  # C4: share of the 300 calls


def shown(path: Path) -> str:
    """A path relative to the repository when it is inside it (reports are shared)."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def burned_ids(records: list[dict], burned_file: Path) -> set[str]:
    burned_texts = {r["text"] for r in read_records(burned_file)}
    return {r["id"] for r in records if r["text"] in burned_texts}


def summarise(run, records, ids: list[str]) -> dict:
    scores = cr.score_run(run, records)
    grounded = cr.score_run(run, records, grounded=True)
    fields = list(next(iter(run.examples.values()))["expected"])
    by_id = {r["id"]: r for r in records}
    n = len(ids)
    exact = sum(scores[i].exact for i in ids)
    per_field = {
        name: {
            "correct": sum(scores[i].fields[name] for i in ids),
            "n": n,
            "wilson": cr.wilson(sum(scores[i].fields[name] for i in ids), n),
        }
        for name in fields
    }
    outcomes = Counter(
        cr.travellers_outcome(run.examples[i]["expected"]["travellers"], run.examples[i]["actual"])
        for i in ids
    )
    expected_status = {i: by_id[i]["expected_status"] for i in ids}
    latencies = sorted(run.examples[i]["latency_ms"] for i in ids)
    families = defaultdict(lambda: [0, 0])
    for i in ids:
        row = families[cr.family(by_id[i]["case_type"])]
        row[0] += scores[i].exact
        row[1] += 1
    return {
        "n": n,
        "exact": exact,
        "exact_wilson": cr.wilson(exact, n),
        "grounded_exact": sum(grounded[i].exact for i in ids),
        "per_field": per_field,
        "profile_exact": sum(scores[i].profile_exact for i in ids),
        "status_exact": sum(scores[i].status == expected_status[i] for i in ids),
        "false_clarifications": sum(
            expected_status[i] == "ready" and scores[i].status == "needs_clarification" for i in ids
        ),
        "failed_calls": sum(1 for i in ids if i in run.errors),
        "errors": dict(Counter(run.errors[i] for i in ids if i in run.errors)),
        "travellers": {k: outcomes.get(k, 0) for k in ("correct", "omitted", "invented", "wrong", "failed")},
        "families": {k: {"exact": v[0], "n": v[1], "wilson": cr.wilson(v[0], v[1])} for k, v in sorted(families.items())},
        "latency_ms": {
            "median": statistics.median(latencies) if latencies else None,
            "p95": latencies[ceil(0.95 * len(latencies)) - 1] if latencies else None,
        },
        "scores": scores,
    }


def examples_for_report(run, records, ids, scores, *, successes=3, failures=8) -> dict:
    by_id = {r["id"]: r for r in records}
    ok = [i for i in ids if scores[i].exact][:successes]
    bad = [i for i in ids if not scores[i].exact]
    shown = []
    for i in ok + bad[:failures]:
        actual = run.examples[i]["actual"]
        wrong = {
            name: {"expected": by_id[i]["expected"].get(name), "actual": None if actual is None else actual.get(name)}
            for name, good in scores[i].fields.items()
            if not good
        }
        shown.append(
            {"id": i, "case_type": by_id[i]["case_type"], "exact": bool(scores[i].exact),
             "text": by_id[i]["text"], "wrong_fields": wrong, "error": run.errors.get(i)}
        )  # fmt: skip
    failures_all = [
        {"id": i, "case_type": by_id[i]["case_type"], "wrong_fields": sorted(n for n, g in scores[i].fields.items() if not g),
         "error": run.errors.get(i)}
        for i in bad
    ]  # fmt: skip
    return {"shown": shown, "all_failures": failures_all}


def paired_block(base_scores, tuned_scores, ids, fields) -> dict:
    return cr.compare(base_scores, tuned_scores, {i: "ready" for i in ids}, fields)


def criteria(tuned: dict, base: dict | None, paired: dict | None, total_calls: int, fields) -> dict:
    c1 = tuned["exact"] >= FLOOR[0] * tuned["n"] / FLOOR[1]
    result = {
        "C1": {"value": f"{tuned['exact']}/{tuned['n']}", "threshold": "≥ 0,80", "ok": c1,
               "wilson_lower": tuned["exact_wilson"][0]},
        "C4": {"value": tuned["failed_calls"], "threshold": f"≤ {int(FAILED_CALLS_MAX * total_calls)}",
               "ok": tuned["failed_calls"] <= int(FAILED_CALLS_MAX * total_calls)},
    }  # fmt: skip
    if base is None or paired is None:
        for key in ("C2", "C3", "C5"):
            result[key] = {"value": "non évalué", "ok": None, "why": "modèle de base non mesuré sur ce jeu"}
        return result
    primary = paired["primary"]
    result["C2"] = {
        "value": f"McNemar p={primary['mcnemar_p']:.2g}, IC95 de la différence [{primary['difference_ci95'][0]:.3f}; {primary['difference_ci95'][1]:.3f}]",
        "ok": primary["mcnemar_p"] < 0.05 and primary["difference"] > 0 and primary["difference_ci95"][0] > 0,
    }
    drops = {name: -row["difference"] for name, row in paired["per_field"].items() if -row["difference"] > FIELD_DROP}
    result["C3"] = {"value": drops or "aucun champ ne perd plus de 0,02", "ok": not drops}
    bad_tuned = tuned["travellers"]["wrong"] + tuned["travellers"]["invented"]
    bad_base = base["travellers"]["wrong"] + base["travellers"]["invented"]
    result["C5"] = {"value": f"ajusté {bad_tuned} / base {bad_base}", "ok": bad_tuned <= bad_base}
    return result


def verdict(criteria_: dict) -> str:
    if not criteria_["C1"]["ok"]:
        return "non confirmé"
    others = [v["ok"] for k, v in criteria_.items() if k != "C1"]
    if any(ok is None for ok in others) or not all(others):
        return "confirmé avec réserve"
    return "confirmé"


def percent(count: int, n: int) -> str:
    return f"{100 * count / n:.1f} %" if n else "—"


def render(report: dict) -> str:
    out = []
    add = out.append
    add("# Jeu de test figé : rapport de confirmation\n")
    add(f"Protocole : `EVALUATION_PROTOCOL_TEST.md` (SHA-256 `{report['protocol_sha256'][:16]}…`), fixé avant la première sortie.\n")
    state = "COMPLET" if report["complete"] else f"**PARTIEL : {report['blocks']} blocs**"
    add(f"Exécution du modèle ajusté : {state} ; jeu `{report['dataset']['sha256'][:12]}…`. "
        f"Chiffre décisif : **{report['decisive']['n']} exemples jamais vus** ; les {report['all']['n']} mesurés sont rapportés à côté.\n")
    add(f"## Verdict : **{report['verdict']}**\n")
    if not report["complete"]:
        add("> Ce verdict est **provisoire** : tous les blocs ne sont pas faits. Il n'est pas celui du protocole tant que "
            "l'exécution n'est pas terminée.\n")
    add("| Critère | Valeur | Seuil | Satisfait |\n|---|---|---|---|")
    for key, row in report["criteria"].items():
        ok = {True: "oui", False: "**non**", None: "non évalué"}[row["ok"]]
        add(f"| {key} | {row['value']} | {row.get('threshold', '')} | {ok} |")
    add("")
    for label, key in (("Chiffre décisif (exemples jamais vus)", "decisive"), ("Tous les exemples mesurés", "all"), ("Exemples déjà utilisés (« brûlés »)", "burned")):
        block = report[key]
        if block is None or block["n"] == 0:
            continue
        add(f"## {label} : {block['n']} exemples, modèle ajusté\n")
        add(f"- **Réponse entièrement juste** : {block['exact']} / {block['n']} = {percent(block['exact'], block['n'])} "
            f"(Wilson 95 % : {100 * block['exact_wilson'][0]:.1f} – {100 * block['exact_wilson'][1]:.1f} %)")
        add(f"- avec l'ancrage déterministe (S5, lecteur figé) : {block['grounded_exact']} / {block['n']}")
        add(f"- statut juste : {block['status_exact']} / {block['n']} ; fausses clarifications : {block['false_clarifications']} ; "
            f"profils justes : {block['profile_exact']} / {block['n']}")
        add(f"- appels en échec : {block['failed_calls']} {block['errors'] or ''}")
        add(f"- nombre de voyageurs : {block['travellers']}")
        add(f"- latence (indicative, machine très chargée) : médiane {block['latency_ms']['median'] / 1000:.1f} s, p95 {block['latency_ms']['p95'] / 1000:.1f} s\n")
        if key == "decisive":
            add("| Champ | Justes | Exactitude | Wilson 95 % |\n|---|---|---|---|")
            for name, row in block["per_field"].items():
                add(f"| `{name}` | {row['correct']} / {row['n']} | {percent(row['correct'], row['n'])} | {100 * row['wilson'][0]:.1f} – {100 * row['wilson'][1]:.1f} % |")
            add("\n| Famille de cas (descriptif) | Exacts | Wilson 95 % |\n|---|---|---|")
            for name, row in block["families"].items():
                add(f"| {name} | {row['exact']} / {row['n']} | {100 * row['wilson'][0]:.0f} – {100 * row['wilson'][1]:.0f} % |")
            add("")
    if report["base"]:
        add("## Modèle de base sur le même jeu\n")
        base = report["base"]
        add(f"- Réponse entièrement juste : {base['exact']} / {base['n']} = {percent(base['exact'], base['n'])}")
        add(f"- nombre de voyageurs : {base['travellers']} ; appels en échec : {base['failed_calls']}\n")
    else:
        add("## Modèle de base\n\n**Non mesuré sur ce jeu** : les critères C2, C3 et C5 ne sont pas évalués ; la référence de la validation "
            "(0 / 150) ne s'y substitue pas.\n")
    if report["validation"]:
        v = report["validation"]
        add("## Validation (déjà vue pendant le développement) et test, côte à côte\n")
        add("| | Validation | Test (exemples jamais vus) |\n|---|---|---|")
        t = report["decisive"]
        add(f"| exemples | {v['n']} | {t['n']} |")
        add(f"| réponse entièrement juste | {v['exact']} ({percent(v['exact'], v['n'])}) | {t['exact']} ({percent(t['exact'], t['n'])}) |")
        add(f"| avec ancrage (S5) | {v['grounded_exact']} | {t['grounded_exact']} |")
        add(f"| nombre de voyageurs juste | {v['travellers']['correct']} / {v['n']} | {t['travellers']['correct']} / {t['n']} |\n")
        add("La validation a servi à choisir, régler et auditer ; le test, non. Les écarts de taille (150 contre 280) et de "
            "population interdisent de lire cette comparaison comme un classement.\n")
    shown = report["examples"]
    add("## Exemples représentatifs (pour rapporter, jamais pour corriger)\n")
    for item in shown["shown"]:
        add(f"### `{item['id']}` ({item['case_type']}) : {'juste' if item['exact'] else 'faux'}\n")
        add(f"> {item['text']}\n")
        for name, pair in item["wrong_fields"].items():
            add(f"- `{name}` : attendu `{pair['expected']}`, obtenu `{pair['actual']}`")
        if item["error"]:
            add(f"- appel en échec : `{item['error']}`")
        add("")
    add(f"## Toutes les erreurs du chiffre décisif ({len(shown['all_failures'])})\n")
    add("| Identifiant | Cas | Champs faux |\n|---|---|---|")
    for item in shown["all_failures"]:
        add(f"| `{item['id']}` | {item['case_type']} | {', '.join(item['wrong_fields']) or item['error'] or ''} |")
    add("\n## Limites\n")
    add("Mêmes limites que le protocole : un seul générateur de cas pour l'entraînement, la validation et le test ; une seule "
        "graine d'entraînement ; extraction brute (la chaîne livrée ajoute l'ancrage, des règles et des questions) ; "
        "latences dépendantes d'une machine très chargée, tournant sur batterie.")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/finetuning/v0.2.1/eval_test.jsonl")
    parser.add_argument("--burned", type=Path, default=HERE / "results/baseline_test20_ids.jsonl")
    parser.add_argument("--protocol", type=Path, default=HERE / "results/EVALUATION_PROTOCOL_TEST.md")
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--validation-tuned", type=Path)
    parser.add_argument("--validation-dataset", type=Path, default=ROOT / "data/finetuning/v0.2.1/eval_validation.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    records = read_records(args.dataset)
    burned = burned_ids(records, args.burned)
    tuned = cr.load_run(args.tuned, "tuned")
    base = cr.load_run(args.base, "base") if args.base else None
    measured = [r["id"] for r in records if r["id"] in tuned.examples and (base is None or r["id"] in base.examples)]
    decisive = [i for i in measured if i not in burned]
    used = [i for i in measured if i in burned]
    tuned_all = summarise(tuned, records, measured)
    tuned_decisive = summarise(tuned, records, decisive)
    base_decisive = summarise(base, records, decisive) if base else None
    paired = None
    if base:
        fields = list(next(iter(tuned.examples.values()))["expected"])
        paired = paired_block(base_decisive["scores"], tuned_decisive["scores"], decisive, fields)
    total_calls = len(measured)
    crit = criteria(tuned_decisive, base_decisive, paired, total_calls, None)
    validation = None
    if args.validation_tuned:
        vrecords = read_records(args.validation_dataset)
        vrun = cr.load_run(args.validation_tuned, "validation")
        validation = summarise(vrun, vrecords, [r["id"] for r in vrecords if r["id"] in vrun.examples])
    report = {
        "protocol_sha256": cr.sha256_of(args.protocol),
        "dataset": {"path": shown(args.dataset), "sha256": cr.sha256_of(args.dataset)},
        "blocks": f"{tuned.blocks_done}/{tuned.blocks_total}",
        "complete": len(measured) == len(records),
        "decisive": tuned_decisive,
        "all": tuned_all,
        "burned": summarise(tuned, records, used) if used else None,
        "base": base_decisive,
        "paired": paired,
        "validation": validation,
        "criteria": crit,
        "verdict": verdict(crit),
        "examples": examples_for_report(tuned, records, decisive, tuned_decisive["scores"]),
        "models": {"tuned": [tuned.model, tuned.digest], "base": None if base is None else [base.model, base.digest]},
    }
    for block in ("decisive", "all", "burned", "base", "validation"):
        if report.get(block):
            report[block].pop("scores", None)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(render(report), encoding="utf-8")
    print(f"{report['verdict']} — {tuned_decisive['exact']}/{tuned_decisive['n']} exacts sur les exemples jamais vus "
          f"({report['blocks']} blocs) — {args.out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
