"""Page « Tableau de bord » : l'état réel du système (rien n'est écrit en dur)."""

import streamlit as st

from coalition_travel.ui.components import call, icon, link_to, model_badge, table


def render(client) -> None:
    st.title("Tableau de bord")
    with st.container(border=True):
        st.markdown("**Par où commencer ?**")
        st.markdown(
            "1. **Simulation complète** : écrivez une demande, validez-la, regardez les agents négocier et les "
            "coalitions se former.\n"
            "2. **Agents**, **Coalitions**, **Shapley** : le détail de la simulation que vous venez de lancer "
            "(vides tant qu'aucune simulation n'a été faite).\n"
            "3. **Tester le modèle LLM** : vérifie seulement ce que le modèle comprend d'un texte, sans rien simuler."
        )
        link_to("simulation", "Lancer une simulation complète", "▶️")
    if st.button("Actualiser", icon="🔄"):
        st.rerun()
    data = call(client.dashboard, spinner="Contrôle des composants…")
    if data is None:
        st.stop()
    health, config, counters = data["health"], data["configuration"], data["counters"]
    banner = {"ok": st.success, "warning": st.warning, "error": st.error}[health["status"]]
    banner(
        {"ok": "Tous les composants répondent.", "warning": "Le système fonctionne avec réserves.",
         "error": "Au moins un composant est en panne."}[health["status"]],
        icon=icon(health["status"]),
    )  # fmt: skip

    st.subheader("Modèle d'extraction")
    model_badge(health["model"])
    columns = st.columns(4)
    columns[0].metric(
        "Modèle configuré", config["model"], help=f"source : {config['model_source']}"
    )
    columns[1].metric("Affiné", "oui" if config["is_tuned_model"] else "non")
    columns[2].metric("Ollama", health["model"].get("server_version") or "injoignable")
    columns[3].metric("Identité", health["model"].get("identity", "?"))

    st.subheader("Activité")
    columns = st.columns(5)
    columns[0].metric("Simulations", counters["simulations"])
    columns[1].metric("Tests du modèle", counters["model_tests"])
    columns[2].metric("Exécutions en erreur", counters["failed"])
    columns[3].metric("Étapes tracées", counters["events"])
    columns[4].metric("Sessions ouvertes", data["active_sessions"])
    last = data["last_run"]
    if last is None:
        st.caption("Aucune exécution enregistrée pour l'instant.")
    else:
        duration = "—" if last["duration_ms"] is None else f"{last['duration_ms'] / 1000:.1f} s"
        st.caption(
            f"Dernière exécution : **{last['kind']}** `{last['run_id']}` — {icon(last['status'])} "
            f"{last['status']} — {last['created_at'][:19].replace('T', ' ')} UTC — {duration} — "
            f"modèle servi : `{last['model_served'] or '—'}`"
        )

    st.subheader("Composants")
    table(
        [
            {"": icon(c["status"]), "Composant": c["name"], "Détail": c["detail"]}
            for c in health["components"]
        ]
    )

    st.subheader("Configuration")
    table(
        [
            {
                "Paramètre": "OLLAMA_MODEL",
                "Valeur": config["model"],
                "Source": config["model_source"],
            },
            {"Paramètre": "OLLAMA_BASE_URL", "Valeur": config["base_url"], "Source": ""},
            {
                "Paramètre": "COALITION_BASE_MODEL (comparaison seulement)",
                "Valeur": config["base_model"],
                "Source": "",
            },
            {
                "Paramètre": "OLLAMA_EMBEDDING_MODEL (RAG)",
                "Valeur": config["embedding_model"],
                "Source": "",
            },
            {
                "Paramètre": "RAG_ANSWER_MODEL (réponses documentaires)",
                "Valeur": config["rag_answer_model"],
                "Source": "",
            },
        ]
    )
    st.caption(
        "Aucun repli silencieux : si le modèle configuré est absent, l'erreur est affichée telle quelle."
    )

    with st.expander("Vérification approfondie du modèle (SHA-256 des fichiers, lent)"):
        if st.button("Lancer la vérification approfondie"):
            report = call(lambda: client.verify_model(deep=True), spinner="Calcul des empreintes…")
            if report:
                table(
                    [
                        {"": icon(c["status"]), "Contrôle": c["label"], "Détail": c["detail"]}
                        for c in report["checks"] + report.get("deep_checks", [])
                    ]
                )
