"""Page « Allocation Shapley » : qui reçoit quelle part de l'économie, et les sommes qui tombent juste."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from coalition_travel.ui.components import explain_if_alone, need_run, table

CHECKS = {
    "shapley_sum_equals_value": "Σ Shapley = valeur de la coalition (exact)",
    "final_shares_sum_equals_value": "Σ parts finales = valeur de la coalition (exact)",
    "rounded_savings_sum_equals_value": "Σ économies arrondies au centime = valeur de la coalition",
    "payments_sum_equals_cost": "Σ paiements = coût négocié de la coalition",
}


def render(client) -> None:
    st.title("Allocation de Shapley")
    st.caption(
        "L'économie d'une coalition est partagée selon la valeur de Shapley : la contribution marginale "
        "moyenne de chaque demande, sur tous les ordres d'arrivée possibles. Calcul exact en fractions, "
        "puis arrondi au centime sans perdre ni créer un centime."
    )
    run = need_run(client)
    if run is None:
        return
    explain_if_alone(run["artifacts"])
    allocation = run["artifacts"]["allocation"]
    if not allocation["blocks"]:
        st.info("Aucune coalition n'a été formée : il n'y a rien à partager.")
        return
    (st.success if allocation["all_checks_hold"] else st.error)(
        "Toutes les vérifications de somme tiennent."
        if allocation["all_checks_hold"]
        else "Une vérification de somme échoue : voir ci-dessous."
    )
    for number, block in enumerate(allocation["blocks"], start=1):
        st.subheader(f"Coalition {number} : {' + '.join(block['unit_ids'])}")
        columns = st.columns(4)
        columns[0].metric("Valeur de la coalition (économie)", block["coalition_value"])
        columns[1].metric("Coût collectif négocié", block["cost"])
        columns[2].metric("Somme des coûts individuels", block["individual_total"])
        columns[3].metric("Offre", block["offer_id"].replace("-20270215", ""))
        table(
            [
                {
                    "Demande": m["unit_id"],
                    "Coût seul": m["reference"],
                    "Shapley φ (exact)": m["shapley"]["exact"],
                    "Shapley (centimes)": round(m["shapley_cents"], 2),
                    "Économie finale": m["saving"],
                    "Paiement final": m["payment"],
                    "Économie (%)": m["saving_percent"],
                }
                for m in block["members"]
            ]
        )
        frame = pd.DataFrame(
            {
                "Demande": [m["unit_id"] for m in block["members"]],
                "Coût seul (€)": [m["reference_cents"] / 100 for m in block["members"]],
                "Paiement en coalition (€)": [m["payment_cents"] / 100 for m in block["members"]],
                "Économie (€)": [m["saving_cents"] / 100 for m in block["members"]],
            }
        )
        figure = go.Figure()
        figure.add_bar(x=frame["Demande"], y=frame["Coût seul (€)"], name="Coût seul")
        figure.add_bar(
            x=frame["Demande"], y=frame["Paiement en coalition (€)"], name="Paiement en coalition"
        )
        figure.update_layout(barmode="group", height=330, margin={"l": 0, "r": 0, "t": 10, "b": 0})
        columns = st.columns(2)
        columns[0].plotly_chart(figure, width="stretch")
        pie = go.Figure(go.Pie(labels=frame["Demande"], values=frame["Économie (€)"], hole=0.45))
        pie.update_layout(
            height=330, margin={"l": 0, "r": 0, "t": 10, "b": 0}, title="Part de l'économie"
        )
        columns[1].plotly_chart(pie, width="stretch")
        if block["projection_active"]:
            st.warning("Une contrainte de budget a modifié le partage (projection sur le cœur).")
        st.caption(f"Écart d'arrondi résiduel : {block['rounding_gap_cents']:.4f} centime(s).")
    st.subheader("Vérification des sommes")
    rows = []
    for check in allocation["checks"]:
        for key, label in CHECKS.items():
            rows.append(
                {
                    "Coalition": " + ".join(check["block"]),
                    "Contrôle": label,
                    "": "✅" if check[key] else "❌",
                }
            )
    table(rows)
    st.subheader("Part de chaque voyageur (par place)")
    table(
        [
            {
                "Demande": t["unit_id"],
                "Profil": t["profile_id"],
                "Place": t["seat_rank"],
                "Montant": t["amount"],
            }
            for t in allocation["travellers"]
        ]
    )
