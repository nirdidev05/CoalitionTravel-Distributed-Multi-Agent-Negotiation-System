"""CoalitionTravel : interface Streamlit.

    streamlit run Multi-Agent/coalition_travel/ui/app.py

L'interface ne contient aucune logique métier : elle parle au backend FastAPI (``COALITION_API_URL``,
par défaut http://127.0.0.1:8000) et montre ce qu'il renvoie.
"""

import streamlit as st

from coalition_travel.config import load_settings
from coalition_travel.ui.client import ApiClient
from coalition_travel.ui.pages import (
    about,
    agents,
    coalitions,
    dashboard,
    documents,
    history,
    llm_test,
    shapley,
    simulation,
)

# (section of the sidebar, title, module, icon, url path). The order is the suggested path: launch a
# simulation first, then look inside it; the tools and the follow-up come after.
PAGES = (
    ("1 · Lancer une simulation", "Simulation complète", simulation, "▶️", "simulation"),
    ("2 · Comprendre le résultat", "Agents et négociation", agents, "🤝", "agents"),
    ("2 · Comprendre le résultat", "Formation des coalitions", coalitions, "👥", "coalitions"),
    ("2 · Comprendre le résultat", "Allocation Shapley", shapley, "⚖️", "shapley"),
    ("Outils et suivi", "Tester le modèle LLM", llm_test, "🧪", "tester-le-modele"),
    ("Outils et suivi", "Tableau de bord", dashboard, "📊", "tableau-de-bord"),
    ("Outils et suivi", "Historique et traçabilité", history, "🗂️", "historique"),
    ("Outils et suivi", "Documents (RAG)", documents, "📄", "documents"),
    ("Aide", "Comprendre CoalitionTravel", about, "💡", "comprendre"),
)


def get_client() -> ApiClient:
    """The API client; a test can put its own in the session before the first run."""
    if "api_client" not in st.session_state:
        st.session_state["api_client"] = ApiClient(load_settings().api_url)
    return st.session_state["api_client"]


def main() -> None:
    st.set_page_config(page_title="CoalitionTravel", page_icon="✈️", layout="wide")
    client = get_client()
    with st.sidebar:
        st.markdown("### ✈️ CoalitionTravel")
        st.caption(
            "Coalitions d'achat de voyages — catalogue et vendeurs fictifs, aucune réservation."
        )
    sections: dict[str, list] = {}
    registry = {}
    for section, title, module, icon, path in PAGES:
        page = st.Page(
            lambda module=module: module.render(client),
            title=title,
            icon=icon,
            url_path=path,
            default=path == "simulation",
        )
        sections.setdefault(section, []).append(page)
        registry[path] = page
    st.session_state["_pages"] = registry
    st.navigation(sections).run()


main()
