"""Page « Agents et négociation » : qui a négocié quoi, avec quels échanges réels."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from coalition_travel.ui.components import euros, explain_if_alone, need_run, table


def render(client) -> None:
    st.title("Agents et négociation")
    st.caption(
        "Détail d'une simulation : quels agents ont négocié, pour quelle demande, et les offres et "
        "contre-offres échangées. Il faut d'abord avoir lancé une **Simulation complète**."
    )
    run = need_run(client)
    if run is None:
        return
    explain_if_alone(run["artifacts"])
    agents = run["artifacts"]["agents"]
    negotiations = run["artifacts"]["negotiations"]
    st.subheader("Agents réellement utilisés")
    columns = st.columns(4)
    columns[0].metric("Négociations", agents["negotiations"])
    columns[1].metric("Offres vendues (SellerAgent)", len(agents["sellers"]))
    columns[2].metric("Concernant votre demande", agents["negotiations_of_the_request"])
    columns[3].metric("Issues", ", ".join(f"{k} : {v}" for k, v in agents["statuses"].items()))
    table([{"Rôle": role, "Description": text} for role, text in agents["roles"].items()])
    st.warning(agents["broker"]["note"], icon="ℹ️")

    st.subheader("Mandats négociés")
    only_mine = st.checkbox("Seulement ceux qui incluent ma demande", value=True)
    rows = [n for n in negotiations if not only_mine or "user" in n["unit_ids"]] or negotiations
    table(
        [
            {
                "Mandat": n["request_key"],
                "Type": "référence individuelle" if n["kind"] == "reference" else "coalition",
                "Demandes": ", ".join(n["unit_ids"]),
                "Offre": n["offer_id"],
                "Places": n["seats"],
                "Issue": n["status"],
                "Accord": euros(n["agreed_total_cents"]),
                "Tours": n["iterations"],
            }
            for n in rows
        ]
    )

    st.subheader("Historique des échanges")
    labels = {
        n[
            "request_key"
        ]: f"{n['request_key']} · {', '.join(n['unit_ids'])} · {n['offer_id']} · {n['status']}"
        for n in rows
    }
    key = st.selectbox("Négociation", list(labels), format_func=labels.get)
    chosen = next(n for n in rows if n["request_key"] == key)
    columns = st.columns(4)
    columns[0].metric("Offre initiale du vendeur", euros(chosen["initial_seller_cents"]))
    columns[1].metric("Offre initiale de l'acheteur", euros(chosen["initial_leader_cents"]))
    columns[2].metric("Offre finale", euros(chosen["agreed_total_cents"]))
    columns[3].metric("Statut", chosen["status"], help=str(chosen["terminal_reason"] or ""))
    table(
        [
            {
                "Appel": e["call"],
                "Agent": "vendeur" if e["actor"] == "seller" else "acheteur (mandataire)",
                "Reçoit": f"{e['received']} {euros(e['received_cents']) if e['received_cents'] is not None else ''}".strip(),
                "Envoie": f"{e['sent']} {euros(e['sent_cents']) if e['sent_cents'] is not None else ''}".strip(),
                "Concession": euros(e["concession_cents"]) if e["concession_cents"] else "",
            }
            for e in chosen["exchanges"]
        ]
    )
    points = [
        (e["call"], e["actor"], e["sent_cents"] / 100)
        for e in chosen["exchanges"]
        if e["sent_cents"]
    ]
    if len(points) > 1:
        frame = pd.DataFrame(points, columns=["call", "actor", "amount"])
        figure = go.Figure()
        for actor, label in (("seller", "vendeur"), ("leader", "acheteur")):
            part = frame[frame.actor == actor]
            figure.add_trace(
                go.Scatter(x=part.call, y=part.amount, mode="lines+markers", name=label)
            )
        figure.update_layout(
            xaxis_title="appel d'agent",
            yaxis_title="total proposé (€)",
            height=320,
            margin={"l": 0, "r": 0, "t": 10, "b": 0},
        )
        st.plotly_chart(figure, width="stretch")
    else:
        st.caption(
            "Accord immédiat : le vendeur propose, l'acheteur accepte (pas de contre-offre)."
        )
    st.markdown("**Acheteurs représentés par ce mandat**")
    table(
        [
            {
                "Demande": b["unit_id"],
                "Profil": b["profile_id"],
                "Places": b["seats"],
                "Budget / personne": b["budget_per_person"] + " €",
            }
            for b in chosen["buyers"]
        ]
    )
    st.caption(f"Empreinte du journal (reproductibilité) : `{chosen['journal_sha256']}`")
