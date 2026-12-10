"""Small display helpers shared by the pages (final mission, P6)."""

import json
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from coalition_travel.ui.client import ApiClient, ApiError

STATUS_ICON = {
    "ok": "✅", "warning": "⚠️", "error": "❌", "skipped": "⏭️", "indisponible": "⛔",
    "running": "⏳", "needs_clarification": "❓", "rejected": "🚫",
}  # fmt: skip


def icon(status: str | None) -> str:
    return STATUS_ICON.get(status or "", "•")


def euros(cents: int | None) -> str:
    if cents is None:
        return "—"
    whole, part = divmod(abs(int(cents)), 100)
    return f"{'-' if cents < 0 else ''}{whole:,}".replace(",", " ") + f",{part:02d} €"


def show_error(error: ApiError) -> None:
    """An API failure, with what the API said and what to do about it."""
    st.error(f"**{error.detail}**" + (f"\n\n`{error.code}`" if error.code else ""), icon="🚨")
    if error.remedy:
        st.info(f"**Remède :** {error.remedy}")


def call(action: Callable[[], Any], *, spinner: str | None = None) -> Any | None:
    """Run an API call; on failure show the error and return None."""
    try:
        if spinner:
            with st.spinner(spinner):
                return action()
        return action()
    except ApiError as error:
        show_error(error)
        return None


def table(rows: list[dict], columns: dict[str, str] | None = None, **options) -> None:
    """A table of dictionaries; ``columns`` maps keys to the headers shown."""
    if not rows:
        st.caption("Aucune donnée.")
        return
    frame = pd.DataFrame(rows)
    if columns:
        frame = frame[[c for c in columns if c in frame.columns]].rename(columns=columns)
    st.dataframe(frame, hide_index=True, width="stretch", **options)


def json_block(value: Any, label: str = "JSON", *, expanded: bool = False) -> None:
    with st.expander(label, expanded=expanded):
        st.code(json.dumps(value, ensure_ascii=False, indent=2, default=str), language="json")


def model_badge(model: dict) -> None:
    """What the person must know about the model: which one, whether it is the verified tuned model."""
    name = model.get("model", "?")
    if model.get("claims_tuned_model"):
        st.success(
            f"Modèle affiné **{name}** — identité vérifiée (digest, gabarit, GGUF).", icon="✅"
        )
    elif not model.get("reachable", model.get("ready")):
        st.error(f"Modèle **{name}** : {model.get('message') or 'indisponible'}", icon="❌")
    elif not model.get("installed", True):
        st.error(f"Modèle **{name}** absent d'Ollama.", icon="❌")
    elif model.get("identity") == "mismatch":
        st.error(
            f"Le modèle servi sous le nom **{name}** n'est pas le modèle affiné gelé.", icon="❌"
        )
    else:
        st.warning(
            f"Modèle **{name}** : {model.get('message') or 'ce n’est pas le modèle affiné du projet'}.",
            icon="⚠️",
        )
    if model.get("remedy"):
        st.caption(f"Remède : {model['remedy']}")


OUTCOME_TEXT = {
    "served_in_coalition": ("success", "Votre demande est placée dans une coalition."),
    "alone_no_beneficial_coalition": (
        "info",
        "Votre demande est servie seule : aucune coalition ne faisait économiser d'argent.",
    ),
    "alone_social_optimum": (
        "info",
        "Votre demande est servie seule : l'optimum collectif ne vous inclut dans aucun groupe.",
    ),
    "no_admissible_offer": ("warning", "Aucune offre du catalogue ne correspond à votre demande."),
    "no_solo_reference": (
        "warning",
        "Aucune offre n'a abouti à un accord pour votre demande seule.",
    ),
    "component_too_large": (
        "warning",
        "Le groupe de demandes compatibles dépasse la limite de calcul exact.",
    ),
    "capacity_model_violated": (
        "error",
        "Les capacités du catalogue sont insuffisantes pour ce lot.",
    ),
}

# Why a request is not in a coalition, in plain words (shown when it is not).
WHY_NOT = {
    "no_admissible_offer": (
        "Le catalogue de démonstration n'a aucun vol qui corresponde à votre demande (trajet, dates, type "
        "de trajet ou préférences) : il n'y a rien à négocier pour vous, donc aucune coalition possible. "
        "Les demandes simulées des autres voyageurs, elles, peuvent former des coalitions entre elles."
    ),
    "alone_no_beneficial_coalition": (
        "Une offre existe pour vous, mais grouper ne fait économiser d'argent à personne : le palier de prix de "
        "groupe (par exemple à partir de 4 places) n'est pas atteint avec les demandes compatibles, ou le prix "
        "négocié pour le groupe n'est pas inférieur à la somme des prix individuels. Votre demande est servie seule."
    ),
    "alone_social_optimum": (
        "Une coalition qui vous inclut est possible, mais la meilleure organisation pour l'ensemble des demandes "
        "ne vous y met pas : votre demande est servie seule."
    ),
    "no_solo_reference": (
        "Aucune offre n'a abouti à un accord de prix pour votre demande seule : sans prix de référence "
        "individuel, elle ne peut pas entrer dans un calcul de coalition."
    ),
    "component_too_large": (
        "Trop de demandes compatibles pour un calcul exact : la demande n'est pas présentée comme optimale."
    ),
    "capacity_model_violated": "Les capacités des offres sont insuffisantes pour ce lot de demandes.",
}
COVERED_EXAMPLE = "Demande couverte par le catalogue (coalition attendue)"


def outcome_banner(code: str | None) -> None:
    kind, message = OUTCOME_TEXT.get(code, ("info", f"Statut de la demande : {code}"))
    getattr(st, kind)(message)


def link_to(path: str, label: str, icon_: str | None = None) -> None:
    """A link to another page of the application (plain bold text outside the navigation)."""
    page = st.session_state.get("_pages", {}).get(path)
    if page is not None:
        st.page_link(page, label=label, icon=icon_)
    else:
        st.markdown(f"**{label}**")


def focus_unit(art: dict) -> str | None:
    return next((u["unit_id"] for u in art.get("units", []) if u["kind"] == "focus"), None)


def explain_if_alone(art: dict) -> None:
    """On a detail page: say plainly when the person's own request is not in any coalition."""
    mine = focus_unit(art)
    blocks = art.get("coalitions", {}).get("blocks", [])
    if mine is None or any(mine in b["unit_ids"] and len(b["unit_ids"]) > 1 for b in blocks):
        return
    code = ((art.get("proposal") or {}).get("status") or {}).get("code")
    st.warning(
        f"**Votre demande n'est dans aucune coalition.** {WHY_NOT.get(code, '')}\n\n"
        "Les coalitions montrées sur cette page sont celles des **demandes simulées** (le carnet de "
        "demandes en attente du catalogue) : elles existent bien, mais ne vous incluent pas.",
        icon="ℹ️",
    )


def need_run(client: ApiClient, key: str = "selected_run") -> dict | None:
    """The simulation run to show on the detail pages (the last one, or one picked from the history)."""
    runs = call(lambda: client.runs(limit=50, kind="simulation")) or []
    done = [r for r in runs if r["status"] == "ok"]
    if not done:
        st.info(
            "Aucune simulation terminée pour l'instant. Cette page montre le **détail d'une simulation** "
            "(négociations, coalitions, partage) : elle reste vide tant que vous n'en avez pas lancé une."
        )
        link_to("simulation", "Lancer une simulation complète", "▶️")
        st.caption(
            "« Tester le modèle LLM » n'en lance pas : cette page-là vérifie seulement ce que le modèle "
            "comprend de votre texte (le JSON), sans créer de demande ni de coalition."
        )
        return None
    labels = {
        r["run_id"]: f"{r['created_at'][:16].replace('T', ' ')} · {r['run_id']} · "
        f"{(r['request_text'] or '')[:70]}"
        for r in done
    }
    default = st.session_state.get(key)
    ids = list(labels)
    index = ids.index(default) if default in ids else 0
    chosen = st.selectbox("Simulation", ids, index=index, format_func=labels.get, key=f"{key}_box")
    st.session_state[key] = chosen
    return call(lambda: client.run(chosen))
