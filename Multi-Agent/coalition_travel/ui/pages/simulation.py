"""Page « Simulation complète » : de la phrase à la proposition, étape par étape, avec de vraies mesures."""

import json
from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

from coalition_travel.ui.components import (
    COVERED_EXAMPLE,
    WHY_NOT,
    call,
    euros,
    icon,
    json_block,
    link_to,
    outcome_banner,
    table,
)


def load_example(title: str) -> None:
    """Callback of the « try an example » button: prepare the form with a ready-made request."""
    state = st.session_state
    state["sim_example"], state["sim_picked"] = title, None
    state["sim_session"], state["sim_result"], state["sim_dialogue"] = None, None, []


def render(client) -> None:
    st.title("Simulation complète")
    st.caption(
        "Du texte libre à la proposition : compréhension par le modèle, validation, questions, "
        "négociation entre agents, coalitions, optimisation et partage de Shapley."
    )
    state = st.session_state
    with st.expander("Comment ça marche ?", expanded=state.get("sim_session") is None):
        st.markdown(
            "1. **Écrivez** votre demande (ou choisissez un exemple) puis cliquez sur **Comprendre ma "
            "demande** : le modèle la lit et le système vous pose des questions s'il manque quelque chose.\n"
            "2. Quand la demande est complète, **vérifiez-la** puis cliquez sur **Valider cette demande et "
            "lancer la simulation** : c'est ce clic qui déclenche les négociations, les coalitions et le "
            "partage.\n"
            "3. Le **résultat** apparaît en dessous, avec les 11 étapes mesurées. Les pages *Agents*, "
            "*Coalitions* et *Shapley* montrent ensuite le détail de cette simulation."
        )
    examples = call(client.examples) or []
    choices = {e["title"]: e for e in examples}
    picked = st.selectbox(
        "Exemple de demande", ["(ma propre demande)", *choices], key="sim_example"
    )
    if picked in choices and state.get("sim_picked") != picked:
        state["sim_text"] = choices[picked]["text"]
        state["sim_picked"] = picked
    if picked in choices:
        st.caption(f"À observer : {choices[picked]['expectation']}")
    state.setdefault("sim_text", "")
    text = st.text_area("Votre demande de voyage", key="sim_text", height=110, max_chars=12000)
    columns = st.columns([1, 1, 3])
    reference = columns[0].date_input("Date de référence", value=date.today(), key="sim_ref")
    if columns[1].button(
        "Comprendre ma demande", type="primary", icon="🧠", disabled=not text.strip()
    ):
        state["sim_dialogue"], state["sim_result"] = [], None
        view = call(
            lambda: client.start_session(text, reference.isoformat()),
            spinner="Le modèle lit votre demande (10 à 60 s)…",
        )
        state["sim_session"] = view
        remember_question(state, view)

    view = state.get("sim_session")
    if view is None:
        st.info("Décrivez votre voyage puis cliquez sur « Comprendre ma demande ».")
        return
    show_dialogue(client, state, view)
    result = state.get("sim_result")
    if result is not None:
        show_result(result)


def remember_question(state, view) -> None:
    if view and view["status"] == "question":
        question = view["question"]["text"]
        dialogue = state.setdefault("sim_dialogue", [])
        if not dialogue or dialogue[-1] != ("assistant", question):
            dialogue.append(("assistant", question))


def show_dialogue(client, state, view) -> None:
    calls = [c for e in view["events"] for c in e.get("llm_calls", [])]
    if calls:
        first = calls[0]
        verified = "vérifié" if first["model_verified"] else "NON vérifié"
        st.caption(
            f"Modèle demandé `{first['requested_model']}` · a répondu `{first['served_model']}` "
            f"({verified}) · {sum(c['duration_seconds'] for c in calls):.1f} s · {len(calls)} appel(s)."
        )
    for role, content in state.get("sim_dialogue", []):
        with st.chat_message(role):
            st.write(content)
    status = view["status"]
    if status == "question":
        reply = st.chat_input("Votre réponse à la question ci-dessus")
        if reply and reply.strip():
            state["sim_dialogue"].append(("user", reply))
            new = call(
                lambda: client.answer(view["session_id"], reply), spinner="Analyse de la réponse…"
            )
            if new is not None:
                state["sim_session"] = new
                remember_question(state, new)
                st.rerun()
    elif status == "ready":
        show_ready(client, state, view)
    else:
        show_stop(view)


def show_stop(view) -> None:
    status = view["status"]
    if status == "needs_clarification":
        st.warning(
            "La demande reste incomplète après les questions posées : "
            + ", ".join(view["missing_fields"] or ["(voir ci-dessous)"])
            + ". Reformulez-la avec ces informations."
        )
    elif status == "unknown_place":
        st.warning(
            "Lieu inconnu du catalogue de démonstration : " + ", ".join(view["unknown_fields"])
        )
    elif status == "forbidden_terms":
        st.error("La demande contient des termes interdits : " + ", ".join(view["forbidden_paths"]))
    else:
        st.error("Demande invalide : " + " ; ".join(view["errors"]))
    json_block(view["events"], "Trace de la compréhension")


def show_ready(client, state, view) -> None:
    request = view["request"]
    st.success(
        "Demande comprise et complète. Vérifiez-la avant de lancer la simulation.", icon="✅"
    )
    table(
        [
            {"Champ": k, "Valeur": json.dumps(v, ensure_ascii=False)}
            for k, v in request.items()
            if v not in (None, [], "")
        ]
    )
    if view["notes"].get("travellers") == "derived":
        st.caption("Le nombre de voyageurs est déduit de votre texte (somme de groupes décrits).")
    if (
        state.get("sim_result") is not None
        and state["sim_result"].get("session_id") == view["session_id"]
    ):
        return
    if st.button("Valider cette demande et lancer la simulation", type="primary", icon="▶️"):
        result = call(
            lambda: client.simulate(view["session_id"]),
            spinner="Négociation, coalitions, optimisation, Shapley…",
        )
        if result is not None:
            result["session_id"] = view["session_id"]
            state["sim_result"] = result
            state["selected_run"] = result["run_id"]
            st.rerun()


def show_result(result: dict) -> None:
    st.divider()
    st.header("Résultat de la simulation")
    summary = result["summary"]
    code = summary.get("request_outcome")
    outcome_banner(code)
    if code != "served_in_coalition":
        st.markdown("**Pourquoi aucune coalition pour vous ?** " + WHY_NOT.get(code, ""))
        st.button(
            "Essayer un exemple qui forme une coalition",
            icon="💡",
            on_click=load_example,
            args=(COVERED_EXAMPLE,),
        )
    columns = st.columns(5)
    columns[0].metric("Négociations", summary["negotiations"])
    columns[1].metric("Coalitions formées (tout le lot)", summary.get("coalitions", 0))
    columns[2].metric("Économie totale du lot", summary.get("total_saving") or "—")
    columns[3].metric("Durée du calcul", f"{result['plan_seconds'] * 1000:.0f} ms")
    columns[4].metric("Exécution", result["run_id"])
    proposal = result["proposal"]
    if proposal and proposal.get("allocation"):
        allocation = proposal["allocation"]
        columns = st.columns(3)
        columns[0].metric("Votre coût seul", euros(allocation["reference_cents"]))
        columns[1].metric(
            "Votre part en coalition",
            euros(allocation["payment_cents"]),
            delta=f"-{euros(allocation['saving_cents'])}",
            delta_color="inverse",
        )
        members = proposal["block"]["members"]
        columns[2].metric("Membres de la coalition", len(members))
        st.caption(
            "Partage : " + " · ".join(f"{m['label']} {euros(m['payment_cents'])}" for m in members)
        )
    for item in (proposal or {}).get("explanations", []):
        if item["level"] in ("status", "modifier"):
            st.markdown(f"- {item['message']}")
    st.subheader("Déroulement réel des 11 étapes")
    table(
        [
            {
                "": icon(s["status"]),
                "Étape": s["label"],
                "Statut": s["status"],
                "Durée (ms)": s["duration_ms"],
                "Entrées": json.dumps(s["inputs"], ensure_ascii=False),
                "Sorties": json.dumps(s["outputs"], ensure_ascii=False),
            }
            for s in result["steps"]
        ]
    )
    timed = [s for s in result["steps"] if s["duration_ms"]]
    if timed:
        frame = pd.DataFrame(
            {"Étape": [s["label"] for s in timed], "Durée (ms)": [s["duration_ms"] for s in timed]}
        )
        figure = px.bar(
            frame, x="Durée (ms)", y="Étape", orientation="h", text="Durée (ms)", log_x=True
        )
        figure.update_layout(
            yaxis={"autorange": "reversed"}, height=380, margin={"l": 0, "r": 0, "t": 10, "b": 0}
        )
        st.plotly_chart(figure, width="stretch")
        st.caption(
            "Échelle logarithmique : l'appel au modèle domine de plusieurs ordres de grandeur le calcul."
        )
    for step in result["steps"]:
        with st.expander(f"{icon(step['status'])} {step['label']}"):
            if step["info"]:
                st.info(step["info"])
            for error in step["errors"]:
                st.error(error)
            columns = st.columns(2)
            columns[0].markdown("**Entrées**")
            columns[0].json(step["inputs"])
            columns[1].markdown("**Sorties**")
            columns[1].json(step["outputs"])
    offers = (proposal or {}).get("offers", [])
    if offers:
        st.subheader("Offres du catalogue examinées pour votre demande")
        reasons = {
            e["params"].get("offer_id"): e["message"]
            for e in proposal["explanations"]
            if e["code"] == "offer_rejected"
        }
        table(
            [
                {
                    "Offre": o["offer_id"],
                    "Départ": o["departure_date"],
                    "Direct": "oui" if o["direct"] else "non",
                    "Places": o["capacity_seats"],
                    "Compatible": "✅" if o["admissible"] else "❌",
                    "Raison": "" if o["admissible"] else reasons.get(o["offer_id"], ""),
                }
                for o in offers
            ]
        )
    st.download_button(
        "Télécharger le rapport complet (JSON)",
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        file_name=f"simulation_{result['run_id']}.json",
        mime="application/json",
    )
    st.subheader("Étape suivante : comprendre le résultat")
    st.caption(
        "Ces trois pages montrent, pour cette simulation, ce qui s'est passé à l'intérieur : "
        "qui a négocié, quelles coalitions ont été comparées, comment l'économie est partagée."
    )
    columns = st.columns(3)
    with columns[0]:
        link_to("agents", "Agents et négociation", "🤝")
        st.caption("Les échanges d'offres entre acheteur et vendeur.")
    with columns[1]:
        link_to("coalitions", "Formation des coalitions", "👥")
        st.caption("Tous les groupes testés, le meilleur, et la preuve.")
    with columns[2]:
        link_to("shapley", "Allocation Shapley", "⚖️")
        st.caption("Qui paie quoi dans la coalition.")
