"""finetuning/compare_runs.py: the statistics against scipy, and the whole report on a tiny synthetic pair.

No model and no network: runs are evaluator-format files built here, with aggregates computed by the
evaluator's own scoring so that the integrity check (my scoring must reproduce the evaluator's) is real.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from coalition_travel.application.request_contracts import TravelRequestDraft

FINETUNING = Path(__file__).resolve().parents[1] / "finetuning"
pytestmark = pytest.mark.skipif(
    not (FINETUNING / "compare_runs.py").is_file(),
    reason="the finetuning kit is not in this checkout",
)


@pytest.fixture(scope="module")
def cr():
    spec = importlib.util.spec_from_file_location("compare_runs", FINETUNING / "compare_runs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_runs"] = module  # a @dataclass looks its module up here
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop("compare_runs", None)


# --- statistics ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("b", "c"), [(0, 0), (0, 6), (3, 3), (1, 9), (5, 20), (40, 12)])
def test_mcnemar_exact_matches_the_binomial_test(cr, b, c):
    scipy_stats = pytest.importorskip("scipy.stats")
    expected = 1.0 if b + c == 0 else scipy_stats.binomtest(min(b, c), b + c, 0.5).pvalue
    assert cr.mcnemar_exact(b, c) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(("k", "n"), [(0, 150), (150, 150), (57, 60), (75, 150), (3, 15)])
def test_wilson_matches_scipy(cr, k, n):
    scipy_stats = pytest.importorskip("scipy.stats")
    reference = scipy_stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    low, high = cr.wilson(k, n)
    assert low == pytest.approx(reference.low, abs=1e-5)
    assert high == pytest.approx(reference.high, abs=1e-5)


def test_holm_is_the_step_down_adjustment(cr):
    adjusted = cr.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adjusted == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})


def test_bootstrap_interval_is_deterministic_and_brackets_the_estimate(cr):
    base, tuned = [0] * 40 + [1] * 10, [1] * 35 + [0] * 5 + [1] * 10
    first = cr.bootstrap_difference(base, tuned)
    assert first == cr.bootstrap_difference(base, tuned)
    estimate = (sum(tuned) - sum(base)) / len(base)
    assert first[0] < estimate < first[1]
    assert cr.bootstrap_difference([0] * 10, [1] * 10) == (1.0, 1.0)


# --- the report on a synthetic pair ------------------------------------------------------------------


def draft(destination="Rome", travellers=2):
    return TravelRequestDraft(destination=destination, travellers=travellers, budget_per_person=100)


def write_run(cr, path, model, actuals):
    """An evaluator result file for ``actuals`` (id -> draft, or None for a failed call)."""
    examples, errors = [], []
    for example_id, actual in actuals.items():
        expected = draft().model_dump(mode="json")
        shown = None if actual is None else actual.model_dump(mode="json")
        scored = cr.score_one(expected, shown, "ready")
        examples.append(
            {
                "id": example_id,
                "expected_status": "ready",
                "actual_status": "ready" if actual else "extraction_error",
                "expected": expected,
                "actual": shown,
                "latency_ms": 1000.0,
            }
        )
        if actual is None:
            errors.append({"id": example_id, "error": "StructuredOutputError"})
    scores = [cr.score_one(e["expected"], e["actual"], e["actual_status"]) for e in examples]
    n = len(examples)
    path.write_text(
        json.dumps(
            {
                "samples": n,
                "request_exact_match": sum(s.exact for s in scores) / n,
                "field_exact_match": {
                    k: sum(s.fields[k] for s in scores) / n for k in scores[0].fields
                },
                "errors": errors,
                "examples": examples,
                "run": {
                    "recorded_at_utc": "2026-12-08T00:00:00+00:00",
                    "dataset": {"sha256": "x"},
                    "configuration": {
                        "model": model,
                        "model_digest": "d",
                        "prompt_version": "v3",
                        "schema_transport": "all-keys-required-v1",
                        "inference_parameters": {"temperature": 0.0, "stream": False, "seed": 0},
                        "timeout_seconds": 300.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return scored


def build_pair(cr, tmp_path, tuned_right):
    ids = [f"x-{n}" for n in range(1, 7)]
    records = [
        {
            "id": i,
            "case_type": "v_digit" if n % 2 else "d_exact",
            "reference_date": "2028-03-06",
            "text": "Rome, nous sommes 2.",
            "expected": draft().model_dump(mode="json"),
            "expected_status": "ready",
        }
        for n, i in enumerate(ids)
    ]
    (tmp_path / "dataset.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    write_run(cr, tmp_path / "base.json", "base", {i: draft("Paris") for i in ids})
    write_run(
        cr,
        tmp_path / "tuned.json",
        "tuned",
        {i: draft() if i in tuned_right else draft("Paris") for i in ids},
    )
    out = tmp_path / "comparison_v0.2.1"  # dots in the name: no extension to replace
    code = cr.main(
        [
            "--dataset", str(tmp_path / "dataset.jsonl"),
            "--baseline", str(tmp_path / "base.json"),
            "--tuned", str(tmp_path / "tuned.json"),
            "--out", str(out),
        ]
    )  # fmt: skip
    assert code == 0
    return json.loads(Path(f"{out}.json").read_text(encoding="utf-8")), Path(f"{out}.md")


def test_the_report_counts_pairs_tests_and_applies_the_rules(cr, tmp_path):
    report, markdown = build_pair(cr, tmp_path, tuned_right={f"x-{n}" for n in range(1, 7)})
    primary = report["raw"]["primary"]
    assert (primary["base"], primary["tuned"]) == (0, 6)
    assert (primary["base_only"], primary["tuned_only"]) == (0, 6)
    assert primary["mcnemar_p"] == pytest.approx(2 / 64)
    assert report["decision"]["R1"]["ok"] is True
    assert report["decision"]["R4"] is None  # the 9 real cases were not given
    assert report["raw"]["per_field"]["destination"]["tuned_only"] == 6
    assert report["integrity"]["base"]["mismatches"] == []
    assert "R1" in markdown.read_text(encoding="utf-8")


def test_a_tuned_model_that_is_right_too_rarely_fails_r1(cr, tmp_path):
    report, _ = build_pair(cr, tmp_path, tuned_right={"x-1", "x-2", "x-3"})
    assert report["raw"]["primary"]["tuned"] == 3
    assert report["decision"]["R1"]["ok"] is False  # 3/6 is below 0.80 and p = 0.25


def test_the_integrity_check_catches_an_aggregate_the_evaluator_did_not_write(cr, tmp_path):
    ids = {"x-1": draft(), "x-2": draft("Paris")}
    write_run(cr, tmp_path / "run.json", "m", ids)
    data = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    data["request_exact_match"] = 1.0  # the file claims more than its examples show
    (tmp_path / "run.json").write_text(json.dumps(data), encoding="utf-8")
    assert cr.load_run(tmp_path / "run.json", "m").provenance["aggregates_recomputed"]["mismatches"]


def test_draft_differences_names_the_fields_and_the_failures(cr, tmp_path):
    write_run(cr, tmp_path / "a.json", "m", {"x-1": draft(), "x-2": draft(), "x-3": None})
    write_run(cr, tmp_path / "b.json", "m", {"x-1": draft(), "x-2": draft("Paris"), "x-3": None})
    a, b = cr.load_run(tmp_path / "a.json", "a"), cr.load_run(tmp_path / "b.json", "b")
    different = cr.draft_differences(a, b, ["x-1", "x-2", "x-3"])
    assert [(d["id"], d["fields"]) for d in different] == [("x-2", ["destination"])]
