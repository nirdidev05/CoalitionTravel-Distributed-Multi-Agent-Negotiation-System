"""Plain-data reports of a planned lot, for the API, the interface and the history (final mission, P4).

Each builder turns a part of a ``TripPlan`` into dictionaries of numbers and strings (JSON ready, amounts
in cents with an euro rendering). Nothing is recomputed here except the *comparison of solvers*, which
runs the exact solvers again on the same game to time them side by side; every other figure is read from
the plan, so what the interface shows is what the business code produced.

Private seller terms (floors) never reach a plan journal, hence never a report.
"""

from collections.abc import Callable
from fractions import Fraction
from time import perf_counter

from coalition_travel.application.coalition_candidates import DEFAULT_LIMITS
from coalition_travel.application.partition_solver import SOLVER_METHODS, solve_component
from coalition_travel.application.trip_planning import TripPlan

AGENT_ROLES = {
    "leader": "MandateLeader : porte le mandat de la coalition (acheteur du groupe)",
    "seller": "SellerAgent : vend l'offre du fournisseur, concède par paliers",
}
BROKER_NOTE = (
    "BrokerAgent : non utilisé sur ce chemin. Les mandats sont négociés directement entre le "
    "MandateLeader et le SellerAgent ; le courtier ne sert qu'aux démonstrations historiques."
)


def euros(cents: int | None) -> str | None:
    """12345 -> '123,45 €' (None stays None)."""
    if cents is None:
        return None
    sign = "-" if cents < 0 else ""
    whole, part = divmod(abs(int(cents)), 100)
    return f"{sign}{whole:,}".replace(",", " ") + f",{part:02d} €"


def _fraction(value: Fraction) -> dict:
    return {"exact": f"{value.numerator}/{value.denominator}", "float": float(value)}


def _short(key: str) -> str:
    return key[:10]


def units_report(plan: TripPlan) -> list[dict]:
    focus = set(plan.focus_request_ids)
    rows = []
    for unit in plan.units:
        rows.append(
            {
                "unit_id": unit.unit_id,
                "kind": "focus" if unit.unit_id in focus else "pool",
                "origin": unit.origin_key,
                "destination": unit.destination_key,
                "trip_type": unit.trip_type,
                "seats": unit.seats,
                "budget_total_cents": int(unit.budget_total_cents),
                "budget_total": euros(int(unit.budget_total_cents)),
                "profiles": [
                    {
                        "profile_id": profile.profile_id,
                        "travellers": profile.traveller_count,
                        "budget_per_person": str(profile.budget_per_person),
                        "direct_flight": profile.direct_flight,
                        "excluded_suppliers": list(profile.excluded_suppliers),
                    }
                    for profile in unit.profiles
                ],
            }
        )
    return rows


def offers_report(plan: TripPlan) -> list[dict]:
    """The public catalogue lot: offers, public price tiers, and who can take them."""
    if plan.stages is None:
        return []
    relation = plan.stages.lot.relation
    rows = []
    for offer in relation.offers:
        rows.append(
            {
                "offer_id": offer.offer_id,
                "supplier_id": offer.supplier_id,
                "origin": offer.origin,
                "destination": offer.destination,
                "departure_date": offer.departure_date.isoformat(),
                "arrival_date": offer.arrival_date.isoformat(),
                "direct": offer.direct,
                "capacity_seats": offer.capacity_seats,
                "tiers": [
                    {
                        "min_seats": tier.min_seats,
                        "list_per_seat_cents": int(tier.list_per_seat),
                        "list_per_seat": euros(int(tier.list_per_seat)),
                    }
                    for tier in offer.tiers
                ],
                "admissible_units": [unit.unit_id for unit in relation.units_for(offer.offer_id)],
            }
        )
    return rows


def references_report(plan: TripPlan) -> list[dict]:
    if plan.stages is None or plan.stages.references is None:
        return []
    rows = []
    for item in plan.stages.references.unit_references:
        rows.append(
            {
                "unit_id": item.unit_id,
                "status": item.status,
                "offer_id": item.offer_id,
                "reference_cents": item.agreed_total_cents,
                "reference": euros(item.agreed_total_cents),
                "turns": item.turns,
                "attempts": [
                    {
                        "offer_id": a.offer_id,
                        "request_key": _short(a.request_key),
                        "status": a.status,
                        "agreed_total_cents": a.agreed_total_cents,
                        "turns": a.turns,
                    }
                    for a in item.attempts
                ],
            }
        )
    return rows


def _mandates(plan: TripPlan) -> dict[str, dict]:
    """request_key -> the mandate it negotiated: one unit (its reference) or a coalition."""
    mandates: dict[str, dict] = {}
    stages = plan.stages
    if stages is None:
        return mandates
    if stages.references is not None:
        for reference in stages.references.unit_references:
            for attempt in reference.attempts:
                mandates[attempt.request_key] = {
                    "kind": "reference",
                    "unit_ids": [reference.unit_id],
                }
    for cost in stages.formation.evaluations:
        for attempt in cost.attempts:
            mandates.setdefault(
                attempt.request_key, {"kind": "coalition", "unit_ids": list(cost.unit_ids)}
            )
    return mandates


def negotiations_report(plan: TripPlan) -> list[dict]:
    """Every negotiation of the plan with its real exchange (offers, counter-offers, concessions)."""
    mandates = _mandates(plan)
    units = {unit.unit_id: unit for unit in plan.units}
    rows = []
    for request_key, journal in plan.journals.items():
        mandate = mandates.get(request_key, {"kind": "unknown", "unit_ids": []})
        exchanges, last_by_actor = [], {}
        for event in journal.events:
            moved = event.outgoing_total_cents
            previous = last_by_actor.get(event.actor)
            concession = previous - moved if previous is not None and moved is not None else None
            if moved is not None:
                last_by_actor[event.actor] = moved
            exchanges.append(
                {
                    "call": event.call_index,
                    "actor": event.actor,
                    "received": event.incoming_type,
                    "received_cents": event.incoming_total_cents,
                    "sent": event.outgoing_type,
                    "sent_cents": moved,
                    "concession_cents": concession,
                }
            )
        buyers = [
            {
                "unit_id": unit_id,
                "profile_id": profile.profile_id,
                "seats": profile.traveller_count,
                "budget_per_person": str(profile.budget_per_person),
            }
            for unit_id in mandate["unit_ids"]
            for profile in units[unit_id].profiles
            if unit_id in units
        ]
        rows.append(
            {
                "request_key": _short(request_key),
                "kind": mandate["kind"],
                "unit_ids": mandate["unit_ids"],
                "offer_id": journal.offer_id,
                "seats": journal.quantity_seats,
                "price_tier_min_seats": journal.selected_price_tier_min_seats,
                "initial_leader_cents": journal.initial_leader_total_cents,
                "initial_seller_cents": journal.initial_seller_total_cents,
                "status": journal.status,
                "terminal_reason": journal.terminal_reason,
                "agreed_total_cents": journal.agreed_total_cents,
                "agreed_total": euros(journal.agreed_total_cents),
                "iterations": journal.router_iterations,
                "journal_sha256": journal.journal_sha256,
                "exchanges": exchanges,
                "buyers": buyers,
            }
        )
    rows.sort(key=lambda row: (row["kind"] != "reference", row["unit_ids"], row["offer_id"]))
    return rows


def agents_report(plan: TripPlan) -> dict:
    """Which agents ran, in which roles, for which mandates (the Broker is stated as not used)."""
    negotiations = negotiations_report(plan)
    focus = set(plan.focus_request_ids)
    mine = [n for n in negotiations if focus & set(n["unit_ids"])]
    sellers = sorted({n["offer_id"] for n in negotiations})
    return {
        "roles": AGENT_ROLES,
        "broker": {"used": False, "note": BROKER_NOTE},
        "negotiations": len(negotiations),
        "sellers": sellers,
        "negotiations_of_the_request": len(mine),
        "statuses": _count(n["status"] for n in negotiations),
        "mandates": [
            {
                "request_key": n["request_key"],
                "kind": n["kind"],
                "unit_ids": n["unit_ids"],
                "seller_offer": n["offer_id"],
                "leader_seats": n["seats"],
                "status": n["status"],
                "agreed_total": n["agreed_total"],
                "iterations": n["iterations"],
                "buyers": n["buyers"],
            }
            for n in negotiations
        ],
    }


def _count(items) -> dict:
    counts: dict = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return counts


def coalitions_report(plan: TripPlan) -> dict:
    """Components, every candidate coalition with its cost and saving, and the structure chosen."""
    if plan.stages is None:
        return {"components": [], "blocks": [], "status": None}
    formation = plan.formation
    references = {
        r.unit_id: r.agreed_total_cents
        for r in (plan.stages.references.unit_references if plan.stages.references else ())
        if r.status == "referenced"
    }
    chosen = {block.unit_ids for block in formation.blocks}
    candidates = []
    for cost in formation.evaluations:
        total_reference = sum(references.get(unit_id, 0) for unit_id in cost.unit_ids)
        candidates.append(
            {
                "unit_ids": list(cost.unit_ids),
                "size": len(cost.unit_ids),
                "feasible": cost.feasible,
                "offer_id": cost.offer_id,
                "cost_cents": cost.cost_cents,
                "cost": euros(cost.cost_cents),
                "reference_total_cents": total_reference,
                "saving_cents": None
                if cost.cost_cents is None
                else total_reference - cost.cost_cents,
                "saving": None
                if cost.cost_cents is None
                else euros(total_reference - cost.cost_cents),
                "chosen": cost.unit_ids in chosen and len(cost.unit_ids) > 1,
                "attempts": [
                    {
                        "offer_id": a.offer_id,
                        "status": a.status,
                        "agreed_total_cents": a.agreed_total_cents,
                        "turns": a.turns,
                    }
                    for a in cost.attempts
                ],
            }
        )
    components = []
    for component in formation.components:
        solution = component.solution
        components.append(
            {
                "component_id": component.component_id[:10],
                "unit_ids": list(component.unit_ids),
                "status": component.status,
                "candidate_count": component.candidate_count,
                "feasible_count": component.feasible_count,
                "negotiation_count": component.negotiation_count,
                "solver": None
                if solution is None
                else {
                    "method": solution.method,
                    "checks": list(solution.checks),
                    "evaluated": solution.evaluated_coalitions,
                    "pruned_pairs": solution.pruned_pairs,
                    "value_cents": solution.value_cents,
                    "structure": [list(block) for block in solution.structure],
                },
            }
        )
    blocks = [
        {
            "unit_ids": list(block.unit_ids),
            "offer_id": block.offer_id,
            "seats": block.seats,
            "reference_total_cents": block.reference_total_cents,
            "cost_cents": block.cost_cents,
            "saving_cents": block.value_cents,
            "reference_total": euros(block.reference_total_cents),
            "cost": euros(block.cost_cents),
            "saving": euros(block.value_cents),
        }
        for block in formation.blocks
    ]
    return {
        "status": formation.status,
        "method": formation.method,
        "cross_checks": list(formation.cross_checks),
        "components": components,
        "candidates": candidates,
        "blocks": blocks,
        "total_reference_cents": formation.total_reference_cents,
        "total_cost_cents": formation.total_cost_cents,
        "total_saving_cents": formation.total_value_cents,
        "total_saving": euros(formation.total_value_cents),
        "unserved": [
            {"unit_id": item.unit_id, "reason": item.reason} for item in formation.unserved
        ],
        "unresolved_unit_ids": list(formation.unresolved_unit_ids),
    }


def solver_comparison(
    plan: TripPlan, *, with_milp: bool = True, milp_solver: Callable | None = None
) -> list[dict]:
    """The exact solvers side by side on every component's game (timed again, same game).

    IDP is the solver of the pipeline; DP and brute force are its cross-checks. Brute force runs only
    up to the limit of units. The MILP (HiGHS) is a research control, not part of the pipeline: its
    solver is injected (``milp_solver``), this module imports no infrastructure.
    """
    if plan.stages is None:
        return []
    limits = plan.formation.limits if plan.formation else DEFAULT_LIMITS
    rows = []
    for component in plan.formation.components:
        game, official = component.game, component.solution
        if game is None or official is None:
            continue
        entry = {
            "component_id": component.component_id[:10],
            "players": len(game.players),
            "feasible_coalitions": len(game.values),
            "methods": [],
        }
        for method in SOLVER_METHODS:
            row = {"method": method, "in_pipeline": method == plan.formation.method}
            if method == "brute_force" and game.n > limits.brute_force_max_units:
                row.update(
                    status="non exécutable", reason=f"plus de {limits.brute_force_max_units} unités"
                )
            else:
                started = perf_counter()
                solved = solve_component(game, method=method, cross_checks=(), limits=limits)
                row.update(
                    status="ok",
                    seconds=perf_counter() - started,
                    value_cents=solved.value_cents,
                    structure=[list(block) for block in solved.structure],
                    evaluated=solved.evaluated_coalitions,
                    agrees_with_pipeline=solved.structure == official.structure,
                )
            entry["methods"].append(row)
        if with_milp:
            entry["methods"].append(_milp_row(game, official, milp_solver))
        rows.append(entry)
    return rows


def _milp_row(game, official, solver) -> dict:
    row = {"method": "milp", "in_pipeline": False, "control": True}
    if solver is None:
        row.update(status="indisponible", reason="contrôle MILP non branché")
        return row
    try:
        started = perf_counter()
        solved = solver(game, certify_with=official)
    except Exception as exc:  # noqa: BLE001 -- a control must never break the report
        row.update(status="indisponible", reason=f"{type(exc).__name__}: {exc}")
        return row
    row.update(
        status="ok",
        seconds=perf_counter() - started,
        value_cents=solved.value_cents,
        structure=[list(block) for block in solved.structure],
        label=solved.label,
        agrees_with_pipeline=solved.structure == official.structure,
    )
    return row


def allocation_report(plan: TripPlan) -> dict:
    """Shapley value per member, final shares in cents, and the sums that must hold."""
    allocation = plan.allocation
    if allocation is None:
        return {"blocks": [], "checks": []}
    blocks, checks = [], []
    for block in allocation.blocks:
        references = dict(block.references_cents)
        phi, y = dict(block.phi), dict(block.y)
        rounded, payments = dict(block.y_rounded), dict(block.payments_cents)
        members = []
        for unit_id in block.unit_ids:
            members.append(
                {
                    "unit_id": unit_id,
                    "reference_cents": references[unit_id],
                    "reference": euros(references[unit_id]),
                    "shapley": _fraction(phi[unit_id]),
                    "shapley_cents": float(phi[unit_id]),
                    "final_share": _fraction(y[unit_id]),
                    "saving_cents": rounded[unit_id],
                    "saving": euros(rounded[unit_id]),
                    "payment_cents": payments[unit_id],
                    "payment": euros(payments[unit_id]),
                    "saving_percent": round(100 * rounded[unit_id] / references[unit_id], 1),
                }
            )
        sums = {
            "block": list(block.unit_ids),
            "shapley_sum_equals_value": sum(phi.values(), Fraction(0)) == block.value_cents,
            "final_shares_sum_equals_value": sum(y.values(), Fraction(0)) == block.value_cents,
            "rounded_savings_sum_equals_value": sum(rounded.values()) == block.value_cents,
            "payments_sum_equals_cost": sum(payments.values()) == block.cost_cents,
        }
        checks.append(sums)
        blocks.append(
            {
                "unit_ids": list(block.unit_ids),
                "offer_id": block.offer_id,
                "cost_cents": block.cost_cents,
                "cost": euros(block.cost_cents),
                "coalition_value_cents": block.value_cents,
                "coalition_value": euros(block.value_cents),
                "individual_total_cents": sum(references.values()),
                "individual_total": euros(sum(references.values())),
                "members": members,
                "projection_active": block.projection_active,
                "rounding_gap_cents": float(block.rounding_gap),
                "max_core_excess": None
                if block.max_core_excess is None
                else _fraction(block.max_core_excess),
            }
        )
    return {
        "version": allocation.allocation_version,
        "theta_cents": allocation.theta_cents,
        "blocks": blocks,
        "checks": checks,
        "all_checks_hold": all(all(v for k, v in c.items() if k != "block") for c in checks),
        "counters": {
            "blocks": allocation.counters.blocks,
            "marginal_contributions": allocation.counters.marginal_contributions,
        },
        "unallocated": [{"unit_id": u.unit_id, "reason": u.reason} for u in allocation.unallocated],
        "travellers": [
            {
                "unit_id": s.unit_id,
                "profile_id": s.profile_id,
                "seat_rank": s.seat_rank,
                "amount_cents": s.amount_cents,
                "amount": euros(s.amount_cents),
            }
            for s in allocation.shares
        ],
    }


def plan_summary(plan: TripPlan) -> dict:
    """The headline facts of a plan, for lists and the history."""
    summary = {
        "plan_status": plan.status,
        "units": len(plan.units),
        "pool_units": len(plan.pool_unit_ids),
        "negotiations": len(plan.journals),
        "catalog_version": plan.catalog_version,
        "pool_version": plan.pool_version,
        "oracle_configuration_id": plan.oracle_configuration_id,
    }
    if plan.stages is not None:
        formation = plan.formation
        summary.update(
            formation_status=formation.status,
            coalitions=len([b for b in formation.blocks if len(b.unit_ids) > 1]),
            total_saving_cents=formation.total_value_cents,
            total_saving=euros(formation.total_value_cents),
            formation_run_id=formation.formation_run_id[:12],
        )
    return summary
