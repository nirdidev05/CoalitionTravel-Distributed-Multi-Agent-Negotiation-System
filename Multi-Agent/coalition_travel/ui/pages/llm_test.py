"""Page « Tester le modèle LLM » : un appel réel au modèle, expliqué de A à F."""

import json
from datetime import date

import streamlit as st

from coalition_travel.ui.components import call, icon, json_block, link_to, model_badge, table

DEFAULT_TEXT = (
    "Bonjour, nous sommes trois amis qui souhaitons voyager de Lyon à Alger le 20 janvier, "
    "retour le 27 janvier, avec un budget de 350 € par personne."
)
DECISIONS = {
    "accepted": ("success", "Demande acceptée : complète, cohérente et justifiée par le texte."),
    "needs_clarification": (
        "warning",
        "Des précisions seraient demandées avant d'aller plus loin.",
    ),
    "rejected": ("error", "Demande rejetée : invalide ou contradictoire."),
    "model_error": (
        "error",
        "Aucune extraction exploitable : le modèle n'a pas pu répondre correctement.",
    ),
}


def render(client) -> None:
    st.title("Tester le modèle LLM")
    st.caption(
        "Envoie votre texte **réellement** au modèle d'extraction via Ollama et montre tout ce qui se "
        "passe : l'appel, la réponse brute, les champs extraits, les anomalies et la validation."
    )
    st.info(
        "**Cette page teste seulement le modèle.** Elle montre ce qu'il a compris de votre texte (le JSON, les "
        "champs, les anomalies) mais **ne crée aucune demande, aucune négociation ni aucune coalition**. "
        "Pour voir les agents négocier, les coalitions se former et l'économie se partager, utilisez "
        "**Simulation complète**.",
        icon="🧪",
    )
    link_to("simulation", "Aller à la Simulation complète", "▶️")
    examples = call(client.examples) or []
    choices = {e["title"]: e["text"] for e in examples}
    picked = st.selectbox("Exemple", ["(ma propre demande)", *choices])
    if picked in choices and st.session_state.get("llm_picked") != picked:
        st.session_state["llm_text"] = choices[picked]
        st.session_state["llm_picked"] = picked
    st.session_state.setdefault("llm_text", DEFAULT_TEXT)
    text = st.text_area("Votre demande de voyage", key="llm_text", height=130, max_chars=12000)
    columns = st.columns([1, 1, 3])
    reference = columns[0].date_input("Date de référence", value=date.today())
    send = columns[1].button(
        "Envoyer au modèle", type="primary", icon="🚀", disabled=not text.strip()
    )
    if send:
        st.session_state["llm_result"] = call(
            lambda: client.llm_test(text, reference.isoformat()),
            spinner="Le modèle analyse la demande (10 à 60 s selon la machine)…",
        )
    result = st.session_state.get("llm_result")
    if result is None:
        st.info("Aucun résultat pour l'instant : cliquez sur « Envoyer au modèle ».")
        return
    show_result(result)


def show_result(result: dict) -> None:
    kind, message = DECISIONS[result["validation"]["decision"]]
    getattr(st, kind)(message, icon=icon({"success": "ok"}.get(kind, kind)))
    tabs = st.tabs(
        ["A · Demande", "B · Appel au modèle", "C · Réponse brute", "D · Champs extraits",
         "E · Analyse des anomalies", "F · Validation"]
    )  # fmt: skip
    with tabs[0]:
        request = result["request"]
        columns = st.columns(3)
        columns[0].metric("Longueur", f"{request['chars']} caractères")
        columns[1].metric("Date de référence", request["reference_date"])
        columns[2].metric("Reçue à", request["received_at"][11:19] + " UTC")
        st.text_area("Texte envoyé", request["text"], height=110, disabled=True)
    with tabs[1]:
        model_badge(result["model"])
        call_info = result["call"]
        if call_info is None:
            st.warning("Aucun appel n'a été émis vers Ollama (entrée refusée avant l'appel).")
        else:
            columns = st.columns(4)
            columns[0].metric("Modèle demandé", call_info["requested_model"])
            columns[1].metric("Modèle qui a répondu", call_info["served_model"] or "—")
            columns[2].metric(
                "Statut",
                f"{icon('ok' if call_info['status'] == 'ok' else 'error')} {call_info['status']}",
            )
            columns[3].metric("Durée", f"{call_info['duration_seconds']:.1f} s")
            columns = st.columns(4)
            columns[0].metric("Code HTTP", call_info["http_status"] or "—")
            columns[1].metric("Modèle vérifié", "oui" if call_info["model_verified"] else "non")
            columns[2].metric(
                "Prompt", call_info["prompt_version"].replace("travel-request-extraction-", "")
            )
            columns[3].metric("Schéma", call_info["schema_version"])
            table(
                [{"Paramètre": k, "Valeur": str(v)} for k, v in call_info["parameters"].items()]
                + [
                    {
                        "Paramètre": "empreinte du prompt système",
                        "Valeur": call_info["system_prompt_sha256"][:16] + "…",
                    }
                ]
                + [
                    {"Paramètre": f"Ollama · {k}", "Valeur": str(v)}
                    for k, v in call_info["timings"].items()
                    if k != "eval_duration"
                ]
            )
            if call_info["error"]:
                st.error(f"Erreur technique : {call_info['error']}")
    with tabs[2]:
        raw = result["raw"]
        if raw.get("refused"):
            st.warning(
                "Réponse d'un autre modèle que celui demandé : affichée pour le diagnostic, jamais utilisée."
            )
        if raw["content"] is None:
            st.warning("Le modèle n'a rien renvoyé d'exploitable.")
        else:
            st.markdown("**Réponse brute du modèle** (contenu du message)")
            st.code(raw["content"], language="json")
            st.caption(
                "JSON valide." if raw["json_valid"] else "Cette réponse n'est pas du JSON valide."
            )
            if raw["response"]:
                json_block(raw["response"], "Réponse HTTP complète d'Ollama (JSON brut)")
    with tabs[3]:
        rows = result["fields"]
        if not rows:
            st.warning("Aucun champ : pas d'extraction exploitable.")
        else:
            table(
                [
                    {
                        "Champ": r["field"],
                        "Valeur": json.dumps(r["final_value"], ensure_ascii=False)
                        if r["final_value"] not in (None, [], "")
                        else "—",
                        "Type": r["type"],
                        "Statut": r["status"],
                    }
                    for r in rows
                ]
            )
            st.caption(
                "« corrigé » ou « retiré » : la couche d'ancrage déterministe a rectifié ou retiré une "
                "valeur que le texte ne justifie pas (le modèle ne gagne jamais contre le texte)."
            )
    with tabs[4]:
        analysis = result["analysis"]
        labels = {
            "missing": ("Champs manquants", "❓"),
            "invalid": ("Valeurs invalides", "❌"),
            "contradictory": ("Contradictions", "⚔️"),
            "ambiguous": ("Ambiguïtés", "🌫️"),
            "to_confirm": ("À confirmer avec la personne", "🤝"),
        }
        if not any(analysis.values()):
            st.success(
                "Aucune anomalie : rien de manquant, d'invalide, de contradictoire ni d'ambigu."
            )
        for key, (label, mark) in labels.items():
            if analysis[key]:
                st.markdown(f"**{mark} {label}**")
                for item in analysis[key]:
                    st.markdown(f"- {item}")
    with tabs[5]:
        validation = result["validation"]
        steps = [
            ("1 · Brouillon brut (réponse du modèle)", validation["raw_draft"]),
            (
                "2 · Brouillon normalisé (ancrage dans le texte, plafond budgétaire)",
                validation["normalized_draft"],
            ),
        ]
        for label, draft in steps:
            if draft is None:
                st.markdown(f"**{label}** — absent")
            else:
                json_block(draft, label)
        pydantic = validation["pydantic"]
        st.markdown(
            f"**3 · Contrat Pydantic** — {icon('ok' if pydantic['valid'] else 'error')} "
            f"{'valide' if pydantic['valid'] else 'invalide'}"
        )
        for error in pydantic["errors"]:
            st.markdown(f"- `{error['field'] or 'réponse'}` : {error['message']}")
        deterministic = validation["deterministic"]
        if deterministic:
            st.markdown(f"**4 · Validation déterministe** — statut `{deterministic['status']}`")
            if deterministic["missing_fields"]:
                st.markdown("- manquants : " + ", ".join(deterministic["missing_fields"]))
            for error in deterministic["errors"]:
                st.markdown(f"- {error}")
        st.markdown(f"**5 · Décision finale** — `{validation['decision']}`")
    st.divider()
    st.download_button(
        "Copier / télécharger les détails techniques (JSON)",
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        file_name=f"test_modele_{result['run_id']}.json",
        mime="application/json",
    )
    st.subheader("Et maintenant ?")
    st.markdown(
        "Ce test s'arrête à la compréhension du texte. Pour aller jusqu'aux négociations, aux coalitions et "
        "au partage de Shapley, envoyez ce même texte à la **Simulation complète**."
    )
    pages = st.session_state.get("_pages", {})
    if "simulation" in pages and st.button(
        "Utiliser ce texte dans la simulation complète", icon="▶️"
    ):
        state = st.session_state
        state["sim_text"], state["sim_example"], state["sim_picked"] = (
            result["request"]["text"],
            "(ma propre demande)",
            "(ma propre demande)",
        )
        state["sim_session"], state["sim_result"], state["sim_dialogue"] = None, None, []
        st.switch_page(pages["simulation"])
    st.caption(f"Exécution enregistrée dans l'historique : `{result['run_id']}`.")
