"""Page « Formation des coalitions » : candidates, coûts, économies, choix et preuves d'optimalité."""

import pandas as pd
import plotly.express as px
import streamlit as st

from coalition_travel.ui.components import euros, explain_if_alone, need_run, table

METHOD_LABELS = {
    "idp": "IDP (utilisé)",
    "dp": "DP",
    "brute_force": "Force brute",
    "milp": "MILP (contrôle)",
}


def render(client) -> None:
    st.title("Formation des coalitions")
    st.caption(
        "Détail d'une simulation : tous les groupes de demandes qui ont été comparés, leur coût et leur "
        "économie, le groupement retenu et la preuve qu'il est le meilleur. Il faut d'abord avoir lancé "
        "une **Simulation complète**."
    )
    run = need_run(client)
    if run is None:
        return
    explain_if_alone(run["artifacts"])
    art = run["artifacts"]
    coalitions, solvers = art["coalitions"], art["solvers"]
    columns = st.columns(5)
    columns[0].metric("Composantes", len(coalitions["components"]))
    columns[1].metric("Coalitions candidates", len(coalitions["candidates"]))
    columns[2].metric("Réalisables", sum(1 for c in coalitions["candidates"] if c["feasible"]))
    columns[3].metric(
        "Coalitions retenues", sum(1 for b in coalitions["blocks"] if len(b["unit_ids"]) > 1)
    )
    columns[4].metric("Économie totale", coalitions["total_saving"])

    st.subheader("Demandes individuelles")
    references = {r["unit_id"]: r for r in art["references"]}
    table(
        [
            {
                "Demande": u["unit_id"],
                "Origine": "ma demande" if u["kind"] == "focus" else "demande simulée",
                "Trajet": f"{u['origin']} → {u['destination']} ({u['trip_type']})",
                "Places": u["seats"],
                "Budget total": u["budget_total"],
                "Coût seul (référence)": references.get(u["unit_id"], {}).get("reference")
                or "aucune offre",
            }
            for u in art["units"]
        ]
    )

    st.subheader("Coalitions candidates")
    st.caption(
        "Contraintes appliquées avant toute négociation : **admissibilité** de chaque demande à chaque offre "
        "(trajet, dates, type de trajet, vol direct, fournisseurs exclus), **capacité** de l'offre (H2) et "
        "**budget par place** défendu par le mandataire ; un groupe n'est candidat que si une offre commune existe."
    )
    left, right = st.columns(2)
    seats = {u["unit_id"]: u["seats"] for u in art["units"]}
    capacity = {o["offer_id"]: o["capacity_seats"] for o in art["offers"]}
    only_feasible = left.checkbox("Seulement les réalisables", value=True)
    only_multi = right.checkbox("Seulement les groupes (≥ 2 demandes)", value=True)
    rows = [
        c
        for c in coalitions["candidates"]
        if (c["feasible"] or not only_feasible) and (c["size"] > 1 or not only_multi)
    ]
    rows.sort(key=lambda c: -(c["saving_cents"] or 0))
    table(
        [
            {
                "Retenue": "⭐" if c["chosen"] else "",
                "Demandes": ", ".join(c["unit_ids"]),
                "Places": sum(seats.get(u, 0) for u in c["unit_ids"]),
                "Offre": c["offer_id"],
                "Capacité de l'offre": capacity.get(c["offer_id"]),
                "Somme des coûts seuls": euros(c["reference_total_cents"]),
                "Coût de la coalition": c["cost"],
                "Économie": c["saving"],
            }
            for c in rows
        ]
    )
    best = [c for c in rows if c["saving_cents"] is not None][:12]
    if best:
        frame = pd.DataFrame(
            {
                "Coalition": [
                    " + ".join(
                        u.replace("pool-lys-alg-", "p").replace("pool-", "") for u in c["unit_ids"]
                    )
                    for c in best
                ],
                "Économie (€)": [c["saving_cents"] / 100 for c in best],
                "Retenue": ["retenue" if c["chosen"] else "candidate" for c in best],
            }
        )
        figure = px.bar(
            frame,
            x="Économie (€)",
            y="Coalition",
            color="Retenue",
            orientation="h",
            color_discrete_map={"retenue": "#2e7d32", "candidate": "#90a4ae"},
        )
        figure.update_layout(
            yaxis={"autorange": "reversed"}, height=380, margin={"l": 0, "r": 0, "t": 10, "b": 0}
        )
        st.plotly_chart(figure, width="stretch")

    st.subheader("Structure retenue et pourquoi")
    for block in coalitions["blocks"]:
        mark = "👥" if len(block["unit_ids"]) > 1 else "👤"
        st.markdown(
            f"{mark} **{' + '.join(block['unit_ids'])}** sur `{block['offer_id']}` ({block['seats']} places) : "
            f"coût {block['cost']} au lieu de {block['reference_total']}, économie **{block['saving']}**."
        )
    st.info(
        f"**Pourquoi cette structure ?** Parmi toutes les façons de partitionner les demandes, c'est celle dont "
        f"l'économie totale ({coalitions['total_saving']}) est maximale. L'algorithme utilisé est IDP ; ses "
        f"résultats ont été recoupés par {', '.join(coalitions['cross_checks'])} (mêmes valeurs, mêmes structures). "
        "Une demande reste seule quand aucun groupe ne lui fait gagner d'argent."
    )
    for unserved in coalitions["unserved"]:
        st.warning(f"{unserved['unit_id']} non servie : {unserved['reason']}")

    st.subheader("Comparaison des algorithmes sur le même jeu de coalitions")
    for component in solvers:
        rows = [
            {
                "Algorithme": METHOD_LABELS.get(m["method"], m["method"]),
                "Statut": m["status"],
                "Économie": euros(m.get("value_cents")),
                "Temps (ms)": None if "seconds" not in m else round(m["seconds"] * 1000, 3),
                "Même structure": "✅"
                if m.get("agrees_with_pipeline")
                else ("—" if m["status"] != "ok" else "❌"),
                "Remarque": m.get("reason") or m.get("label") or "",
            }
            for m in component["methods"]
        ]
        st.caption(
            f"Composante {component['component_id']} : {component['players']} demandes, "
            f"{component['feasible_coalitions']} coalitions réalisables."
        )
        table(rows)
    st.caption(
        "Le **MILP** (programmation linéaire en nombres entiers, HiGHS) est un *objet de recherche* : il "
        "confirme le résultat mais **n'est pas intégré au pipeline**. La force brute n'est exécutée "
        "que jusqu'à la limite d'unités fixée."
    )
