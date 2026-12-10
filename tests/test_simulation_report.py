"""Reports of a planned lot, the stage observer and the agents of the path (final mission, P4)."""

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
from coalition_travel.application import simulation_report as R
from coalition_travel.application.request_contracts import TravelRequestDraft
from coalition_travel.application.stage_trace import StageEvent, stage
from coalition_travel.application.trip_planning import PlanningInput, PlanningRequest, plan_lot
from coalition_travel.infrastructure.demand.demand_pool import load_demand_pool
from coalition_travel.infrastructure.negotiation.market import open_simulated_market
from coalition_travel.infrastructure.optimization.exact_milp import solve_component_milp

ROOT = Path(__file__).resolve().parents[1]
REF = date(2026, 12, 4)
COVERED = {
    "origin": "Lyon", "destination": "Alger", "travellers": 3, "budget_per_person": "320",
    "currency": "EUR", "trip_type": "round_trip", "departure_after": "2027-02-15",
    "departure_before": "2027-02-15", "return_after": "2027-02-25", "return_before": "2027-02-25",
    "direct_flight": "any", "profiles": [],
}  # fmt: skip
NOT_COVERED = {**COVERED, "departure_after": "2027-01-20", "departure_before": "2027-01-20",
               "return_after": "2027-01-27", "return_before": "2027-01-27"}  # fmt: skip


def plan_for(fields, observer=None):
    draft = TravelRequestDraft.model_validate(fields)
    market = open_simulated_market(ROOT / "data" / "catalog" / "catalog_v2.json", REF)
    pool = load_demand_pool(ROOT / "data" / "demand" / "demand_pool_v2.jsonl")
    planning = PlanningInput((PlanningRequest("user", draft),), pool, REF)
    return plan_lot(planning, market, observer=observer)


@pytest.fixture(scope="module")
def plan():
    return plan_for(COVERED)


# --- the observer never changes a result --------------------------------------------------------


def test_an_observed_plan_is_the_same_plan_as_an_unobserved_one(plan):
    events = []
    observed = plan_for(COVERED, observer=events.append)
    assert observed.formation.result_sha256 == plan.formation.result_sha256
    assert observed.allocation.allocation_sha256 == plan.allocation.allocation_sha256
    assert observed.invariants == plan.invariants
    assert [j.journal_sha256 for j in observed.journals.values()] == [
        j.journal_sha256 for j in plan.journals.values()
    ]
    assert events and all(isinstance(event, StageEvent) for event in events)


def test_the_stages_arrive_in_the_order_they_ran_with_real_durations_and_facts():
    events = []
    plan_for(COVERED, observer=events.append)
    names = [event.name for event in events]
    assert names == [
        "units", "pool", "admissibility", "references", "candidates", "negotiations", "solve",
        "formation", "invariants", "allocation",
    ]  # fmt: skip
    assert all(event.seconds >= 0 for event in events)
    facts = {event.name: event.detail for event in events}
    assert facts["units"] == {"focus": 1, "rejected": 0}
    assert facts["pool"]["pool_units"] == 4
    assert (
        facts["admissibility"]["status"] == "optimizable" and facts["admissibility"]["units"] == 5
    )
    assert facts["references"]["referenced"] == 5
    assert facts["candidates"]["candidates"] == 31 == facts["negotiations"]["candidates"]
    assert facts["negotiations"]["feasible"] == 31 and facts["negotiations"]["attempts"] == 62
    assert facts["solve"]["method"] == "idp" and facts["solve"]["checks"] == ["dp", "brute_force"]
    assert facts["formation"]["status"] == "optimized"
    assert facts["invariants"]["journals"] == facts["formation"]["oracle_calls"] == 62
    assert facts["allocation"]["blocks"] == 2


def test_a_rejected_request_stops_after_its_units_stage():
    events = []
    plan = plan_for({**COVERED, "destination": None}, observer=events.append)
    assert plan.status == "request_rejected" and [e.name for e in events] == ["units"]
    assert events[0].detail == {"focus": 0, "rejected": 1}


def test_a_stage_that_fails_emits_nothing():
    events = []
    with pytest.raises(RuntimeError), stage(events.append, "boom"):
        raise RuntimeError("the stage fails")
    assert events == []
    with stage(None, "quiet") as facts:  # no observer: the block still runs
        facts["x"] = 1


# --- the reports --------------------------------------------------------------------------------


def test_units_and_offers_are_the_lot_the_business_code_built(plan):
    units = {u["unit_id"]: u for u in R.units_report(plan)}
    assert set(units) == {"user", *(f"pool-lys-alg-0{i}" for i in range(1, 5))}
    assert units["user"]["kind"] == "focus" and units["user"]["seats"] == 3
    assert units["user"]["profiles"][0]["travellers"] == 3
    offers = {o["offer_id"]: o for o in R.offers_report(plan)}
    assert len(offers) == 5
    brs = offers["lys-alg-brs-20270215"]
    assert "user" in brs["admissible_units"] and brs["capacity_seats"] == 40
    assert [t["min_seats"] for t in brs["tiers"]] == [1, 3, 6]
    assert offers["mrs-alg-orv-20270215"]["admissible_units"] == []


def test_no_private_seller_term_reaches_a_report(plan):
    everything = json.dumps(
        [
            R.offers_report(plan),
            R.negotiations_report(plan),
            R.agents_report(plan),
            R.coalitions_report(plan),
            R.allocation_report(plan),
        ]
    ).lower()
    assert "floor" not in everything and "seller_floor" not in everything


def test_every_negotiation_shows_its_real_exchange(plan):
    negotiations = R.negotiations_report(plan)
    assert len(negotiations) == len(plan.journals) == 62
    assert {n["kind"] for n in negotiations} == {"reference", "coalition"}
    first = next(n for n in negotiations if n["kind"] == "reference")
    assert first["exchanges"][0]["actor"] == "seller" and first["exchanges"][0]["sent"] == "PROPOSE"
    assert (
        first["status"] == "agreement"
        and first["agreed_total_cents"] == first["exchanges"][-1]["sent_cents"]
    )
    assert first["buyers"] and first["buyers"][0]["unit_id"] in first["unit_ids"]
    for item in negotiations:
        assert item["iterations"] == len(item["exchanges"])
    coalition = next(n for n in negotiations if n["kind"] == "coalition" and len(n["unit_ids"]) > 2)
    assert {b["unit_id"] for b in coalition["buyers"]} == set(coalition["unit_ids"])


def test_the_agents_report_says_the_broker_is_not_used(plan):
    agents = R.agents_report(plan)
    assert agents["broker"]["used"] is False and "non utilisé" in agents["broker"]["note"]
    assert agents["negotiations"] == 62 and agents["statuses"] == {"agreement": 62}
    assert set(agents["roles"]) == {"leader", "seller"}
    assert agents["negotiations_of_the_request"] > 0


def test_the_broker_agent_is_never_imported_by_the_planning_path():
    code = (
        "import sys\n"
        "sys.path.insert(0, 'Multi-Agent')\n"
        "from datetime import date\n"
        "from coalition_travel.application.request_contracts import TravelRequestDraft\n"
        "from coalition_travel.application.trip_planning import PlanningInput, PlanningRequest, plan_lot\n"
        "from coalition_travel.infrastructure.demand.demand_pool import load_demand_pool\n"
        "from coalition_travel.infrastructure.negotiation.market import open_simulated_market\n"
        "ref = date(2026, 12, 4)\n"
        f"d = TravelRequestDraft.model_validate({COVERED!r})\n"
        "m = open_simulated_market('data/catalog/catalog_v2.json', ref)\n"
        "p = load_demand_pool('data/demand/demand_pool_v2.jsonl')\n"
        "plan_lot(PlanningInput((PlanningRequest('user', d),), p, ref), m)\n"
        "print('BrokerAgent' in sys.modules, 'Entry' in sys.modules)\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], check=False, cwd=ROOT, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["False", "False"]


def test_the_coalitions_report_lists_every_candidate_and_marks_the_chosen_ones(plan):
    report = R.coalitions_report(plan)
    assert report["status"] == "optimized" and len(report["candidates"]) == 31
    chosen = [c["unit_ids"] for c in report["candidates"] if c["chosen"]]
    assert sorted(chosen) == sorted(
        b["unit_ids"] for b in report["blocks"] if len(b["unit_ids"]) > 1
    )
    for candidate in report["candidates"]:
        if candidate["feasible"]:
            assert (
                candidate["saving_cents"]
                == candidate["reference_total_cents"] - candidate["cost_cents"]
            )
    assert report["total_saving_cents"] == sum(b["saving_cents"] for b in report["blocks"])
    assert report["cross_checks"] == ["dp", "brute_force"]
    assert report["components"][0]["solver"]["checks"] == ["dp", "brute_force"]


def test_the_solvers_agree_on_the_same_game_and_the_milp_is_a_labelled_control(plan):
    (component,) = R.solver_comparison(plan, milp_solver=solve_component_milp)
    methods = {m["method"]: m for m in component["methods"]}
    assert set(methods) == {"idp", "dp", "brute_force", "milp"}
    assert methods["idp"]["in_pipeline"] and not methods["milp"]["in_pipeline"]
    assert methods["milp"]["control"] is True
    values = {m["value_cents"] for m in methods.values() if m["status"] == "ok"}
    assert values == {plan.formation.total_value_cents}
    assert all(m["agrees_with_pipeline"] for m in methods.values() if m["status"] == "ok")
    assert all(m["seconds"] >= 0 for m in methods.values())
    assert R.solver_comparison(plan, with_milp=False)[0]["methods"][-1]["method"] == "brute_force"


def test_without_a_milp_solver_the_control_row_says_so_and_nothing_else_changes(plan):
    (component,) = R.solver_comparison(plan)
    milp = component["methods"][-1]
    assert milp["method"] == "milp" and milp["status"] == "indisponible" and milp["control"] is True
    assert [m["status"] for m in component["methods"][:3]] == ["ok", "ok", "ok"]


def test_the_allocation_report_shows_shapley_and_the_sums_that_must_hold(plan):
    report = R.allocation_report(plan)
    assert report["all_checks_hold"] is True and len(report["blocks"]) == 2
    for block in report["blocks"]:
        members = block["members"]
        assert sum(m["saving_cents"] for m in members) == block["coalition_value_cents"]
        assert sum(m["payment_cents"] for m in members) == block["cost_cents"]
        assert sum(m["reference_cents"] for m in members) == block["individual_total_cents"]
        assert (
            block["individual_total_cents"] - block["cost_cents"] == block["coalition_value_cents"]
        )
        for member in members:
            assert member["reference_cents"] - member["payment_cents"] == member["saving_cents"]
            assert "/" in member["shapley"]["exact"]
    assert {t["unit_id"] for t in report["travellers"]} == {u.unit_id for u in plan.units}


def test_a_request_the_catalogue_does_not_cover_is_honest_about_it():
    plan = plan_for(NOT_COVERED)
    assert plan.status == "planned"
    references = {r["unit_id"]: r for r in R.references_report(plan)}
    assert (
        references["user"]["status"] == "no_admissible_offer"
        and references["user"]["reference"] is None
    )
    coalitions = R.coalitions_report(plan)
    assert all("user" not in block["unit_ids"] for block in coalitions["blocks"])
    assert {u["unit_id"] for u in coalitions["unserved"]} == {"user"}
    assert R.allocation_report(plan)["all_checks_hold"] is True


def test_a_rejected_plan_has_empty_reports():
    plan = plan_for({**COVERED, "destination": None})
    assert plan.status == "request_rejected"
    assert R.offers_report(plan) == [] and R.references_report(plan) == []
    assert R.coalitions_report(plan)["blocks"] == [] and R.solver_comparison(plan) == []
    assert R.allocation_report(plan) == {"blocks": [], "checks": []}
    assert R.plan_summary(plan)["plan_status"] == "request_rejected"


def test_the_euro_rendering_of_cents():
    assert R.euros(12345) == "123,45 €" and R.euros(5) == "0,05 €" and R.euros(None) is None
    assert R.euros(-250) == "-2,50 €" and R.euros(123456789) == "1 234 567,89 €"
