"""Page « Historique et traçabilité » : tout ce qui a été fait, avec le modèle réellement servi."""

import json

import streamlit as st

from coalition_travel.ui.components import call, icon, json_block, table


def render(client) -> None:
    st.title("Historique et traçabilité")
    st.caption(
        "Chaque exécution est enregistrée dans SQLite : demande d'origine, modèle demandé et modèle "
        "servi, étapes avec leurs durées, validations, négociations, coalitions, allocations et erreurs."
    )
    columns = st.columns([1, 1, 3])
    kind = columns[0].selectbox("Type", ["tous", "simulation", "llm_test"])
    status = columns[1].selectbox(
        "Statut", ["tous", "ok", "error", "needs_clarification", "rejected", "running"]
    )
    runs = call(lambda: client.runs(limit=200, kind=None if kind == "tous" else kind)) or []
    runs = [r for r in runs if status == "tous" or r["status"] == status]
    export = st.columns(4)
    export[0].download_button(
        "Exporter tout (JSON)",
        call(client.export_json) or b"",
        "historique.json",
        "application/json",
    )
    export[1].download_button(
        "Exécutions (CSV)",
        call(lambda: client.export_csv("runs")) or b"",
        "executions.csv",
        "text/csv",
    )
    export[2].download_button(
        "Étapes (CSV)", call(lambda: client.export_csv("events")) or b"", "etapes.csv", "text/csv"
    )
    if not runs:
        st.info("Aucune exécution enregistrée avec ces filtres.")
        return
    table(
        [
            {
                "": icon(r["status"]),
                "Exécution": r["run_id"],
                "Date (UTC)": r["created_at"][:19].replace("T", " "),
                "Type": r["kind"],
                "Statut": r["status"],
                "Modèle demandé": r["model_requested"],
                "Modèle servi": r["model_served"] or "—",
                "Durée (s)": None
                if r["duration_ms"] is None
                else round(r["duration_ms"] / 1000, 2),
                "Demande": (r["request_text"] or "")[:80],
            }
            for r in runs
        ]
    )
    labels = {
        r["run_id"]: f"{r['created_at'][:16].replace('T', ' ')} · {r['run_id']} · {r['kind']}"
        for r in runs
    }
    chosen = st.selectbox("Détail d'une exécution", list(labels), format_func=labels.get)
    run = call(lambda: client.run(chosen))
    if run is None:
        return
    show_run(client, run)


def show_run(client, run: dict) -> None:
    columns = st.columns(4)
    columns[0].metric("Statut", f"{icon(run['status'])} {run['status']}")
    columns[1].metric("Modèle demandé", run["model_requested"] or "—")
    columns[2].metric("Modèle servi", run["model_served"] or "—")
    columns[3].metric(
        "Durée", "—" if run["duration_ms"] is None else f"{run['duration_ms'] / 1000:.2f} s"
    )
    st.text_area("Demande d'origine", run["request_text"] or "", height=90, disabled=True)
    if run["error"]:
        st.error(run["error"])
    if run["summary"]:
        json_block(run["summary"], "Résumé")
    tabs = st.tabs(
        ["Étapes", "Résultats enregistrés", "Négociations", "Coalitions", "Allocation", "Erreurs"]
    )
    events = run["events"]
    with tabs[0]:
        table(
            [
                {
                    "#": e["seq"],
                    "Heure (UTC)": e["at"][11:23],
                    "Étape": e["step"],
                    "Statut": f"{icon(e['status'])} {e['status']}",
                    "Durée (ms)": e["duration_ms"],
                }
                for e in events
            ]
        )
        for event in events:
            if event["payload"]:
                json_block(event["payload"], f"#{event['seq']} {event['step']}")
    artifacts = run["artifacts"]
    with tabs[1]:
        if not artifacts:
            st.caption("Aucun résultat enregistré.")
        for name in sorted(artifacts):
            json_block(artifacts[name], name)
    with tabs[2]:
        negotiations = artifacts.get("negotiations")
        if negotiations:
            st.write(
                f"{len(negotiations)} négociation(s) ; voir la page *Agents et négociation* pour le détail."
            )
            table(
                [
                    {
                        "Mandat": n["request_key"],
                        "Demandes": ", ".join(n["unit_ids"]),
                        "Offre": n["offer_id"],
                        "Issue": n["status"],
                        "Accord": n["agreed_total"],
                    }
                    for n in negotiations[:200]
                ]
            )
        else:
            st.caption("Pas de négociation dans cette exécution.")
    with tabs[3]:
        coalitions = artifacts.get("coalitions")
        if coalitions:
            table(
                [
                    {
                        "Demandes": ", ".join(b["unit_ids"]),
                        "Offre": b["offer_id"],
                        "Coût": b["cost"],
                        "Économie": b["saving"],
                    }
                    for b in coalitions["blocks"]
                ]
            )
        else:
            st.caption("Pas de coalition dans cette exécution.")
    with tabs[4]:
        allocation = artifacts.get("allocation")
        if allocation and allocation["blocks"]:
            for block in allocation["blocks"]:
                table(
                    [
                        {"Demande": m["unit_id"], "Paiement": m["payment"], "Économie": m["saving"]}
                        for m in block["members"]
                    ]
                )
        else:
            st.caption("Pas d'allocation dans cette exécution.")
    with tabs[5]:
        failures = [e for e in events if e["status"] != "ok"]
        if run["error"] or failures:
            st.error(run["error"] or "Étapes en erreur :")
            for event in failures:
                st.write(f"#{event['seq']} {event['step']}")
                st.code(json.dumps(event["payload"], ensure_ascii=False, indent=2))
        else:
            st.success("Aucune erreur dans cette exécution.")
    st.divider()
    confirm = st.checkbox(
        "Je confirme vouloir supprimer cette exécution et ses traces", key=f"del_{run['run_id']}"
    )
    clicked = st.button("Supprimer l'exécution", disabled=not confirm, icon="🗑️")
    if clicked and call(lambda: client.delete_run(run["run_id"])):
        st.success("Exécution supprimée.")
        st.rerun()
