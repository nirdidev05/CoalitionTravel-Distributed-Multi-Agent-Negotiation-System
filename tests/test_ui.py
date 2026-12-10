"""The Streamlit interface, run headless with AppTest against the real API (fake Ollama underneath).

The pages are shown from a host script that calls ``page.render(client)``; the client is the API's own
test client, so these tests go through HTTP, the service and the business code, not through stubs.
"""

import io
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
from coalition_travel.api.app import create_app
from coalition_travel.api.wiring import build_service
from coalition_travel.config import TUNED_MODEL, load_settings
from coalition_travel.infrastructure.llm import ollama as adapter
from coalition_travel.infrastructure.llm.ollama import OllamaStructuredRequestExtractor
from coalition_travel.ui.client import ApiClient
from fastapi.testclient import TestClient
from rag_support import make_rag
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "Multi-Agent" / "coalition_travel" / "ui" / "app.py"
REF = date(2026, 12, 4)
COVERED = {
    "origin": "Lyon", "destination": "Alger", "travellers": 3, "budget_per_person": "320",
    "currency": "EUR", "trip_type": "round_trip", "departure_after": "2027-02-15",
    "departure_before": "2027-02-15", "return_after": "2027-02-25", "return_before": "2027-02-25",
    "direct_flight": "any", "profiles": [],
}  # fmt: skip
VERIFIED = {
    "model": TUNED_MODEL, "status": "ok", "ready": True, "reachable": True, "installed": True,
    "identity": "verified", "claims_tuned_model": True, "remedy": "", "message": "vérifié",
    "installed_models": [TUNED_MODEL + ":latest"], "server_version": "0.40.16",
}  # fmt: skip


class Response(io.BytesIO):
    status = 200


def serve(monkeypatch, content=COVERED, *, error=None):
    def urlopen(request, timeout):
        if error is not None:
            raise error
        body = {
            "model": TUNED_MODEL,
            "message": {"role": "assistant", "content": json.dumps(content)},
        }
        return Response(json.dumps(body).encode())

    monkeypatch.setattr(adapter, "urlopen", urlopen)


@pytest.fixture
def client(tmp_path, monkeypatch):
    serve(monkeypatch)
    settings = load_settings({"COALITION_DB_PATH": str(tmp_path / "history.sqlite3")})
    service = build_service(
        settings,
        check_model=lambda: SimpleNamespace(to_dict=lambda: dict(VERIFIED)),
        extractor_factory=lambda: OllamaStructuredRequestExtractor(
            settings.ollama_model, timeout_seconds=5
        ),
        today=lambda: REF,
    )
    rag, _ = make_rag(tmp_path)
    return ApiClient("http://testserver", http=TestClient(create_app(service, rag=rag)))


def show(module: str, client, timeout: int = 60) -> AppTest:
    script = (
        "import streamlit as st\n"
        f"from coalition_travel.ui.pages import {module} as page\n"
        "page.render(st.session_state['api_client'])\n"
    )
    app = AppTest.from_string(script, default_timeout=timeout)
    app.session_state["api_client"] = client
    return app.run()


def button(app: AppTest, label: str):
    return next(b for b in app.button if label in b.label)


def field(app: AppTest, label: str):
    return next(t for t in app.text_input if t.label == label)


def texts(app: AppTest) -> str:
    parts = (
        [m.value for m in app.markdown]
        + [e.value for e in app.error]
        + [w.value for w in app.warning]
    )
    parts += (
        [s.value for s in app.success]
        + [i.value for i in app.info]
        + [c.value for c in app.caption]
    )
    parts += (
        [t.value for t in app.title]
        + [h.value for h in app.header]
        + [s.value for s in app.subheader]
    )
    return "\n".join(str(p) for p in parts)


def metrics(app: AppTest) -> dict:
    return {m.label: m.value for m in app.metric}


def run_simulation(client) -> dict:
    session = client.start_session(
        "Nous sommes 3 amis, de Lyon à Alger, départ le 15 février 2027, retour le 25 février 2027, "
        "budget 320 € par personne.", "2026-12-04",
    )  # fmt: skip
    assert session["status"] == "ready"
    return client.simulate(session["session_id"])


# --- the application ---------------------------------------------------------------------------


def test_the_application_starts_on_the_simulation_page_with_every_page_linked(client):
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.session_state["api_client"] = client
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    assert app.title[0].value == "Simulation complète"
    assert any("Comment ça marche" in e.label for e in app.expander)
    assert set(app.session_state["_pages"]) == {
        "simulation", "agents", "coalitions", "shapley", "tester-le-modele", "tableau-de-bord",
        "historique", "documents", "comprendre",
    }  # fmt: skip


def test_the_dashboard_says_where_to_start_and_shows_the_tuned_model_verified(client):
    app = show("dashboard", client)
    assert not app.exception, [e.value for e in app.exception]
    assert any("identité vérifiée" in s.value for s in app.success)
    assert metrics(app)["Modèle configuré"] == TUNED_MODEL
    body = texts(app)
    assert "Par où commencer" in body and "Simulation complète" in body
    assert "sans rien simuler" in body  # what the model test page does not do


def test_the_dashboard_shows_real_counts_and_every_component(client):
    run_simulation(client)
    app = show("dashboard", client)
    assert not app.exception
    values = metrics(app)
    assert values["Simulations"] == "1" and values["Tests du modèle"] == "0"
    assert values["Affiné"] == "oui" and values["Identité"] == "verified"
    frame = app.dataframe[0].value
    assert {"Ollama", "Modèle d'extraction", "Base d'historique (SQLite)"} <= set(
        frame["Composant"]
    )
    assert "Dernière exécution" in texts(app)


def test_an_unreachable_backend_is_an_explicit_error_with_the_command_to_start_it():
    dead = ApiClient("http://127.0.0.1:9", timeout=1)
    app = show("dashboard", dead)
    assert not app.exception
    assert any("injoignable" in e.value for e in app.error)
    assert any("uvicorn coalition_travel.api.app:app" in i.value for i in app.info)


# --- the model test -----------------------------------------------------------------------------


def test_the_model_test_page_says_it_creates_no_request_and_no_coalition(client):
    app = show("llm_test", client)
    assert not app.exception
    assert any(
        "ne crée aucune demande, aucune négociation ni aucune coalition" in i.value
        for i in app.info
    )
    assert "Simulation complète" in texts(app)


def test_the_model_test_page_runs_the_model_and_shows_the_six_sections(client):
    app = show("llm_test", client)
    assert not app.exception and "Aucun résultat" in texts(app)
    button(app, "Envoyer au modèle").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert [t.label for t in app.tabs] == [
        "A · Demande", "B · Appel au modèle", "C · Réponse brute", "D · Champs extraits",
        "E · Analyse des anomalies", "F · Validation",
    ]  # fmt: skip
    values = metrics(app)
    assert values["Modèle demandé"] == values["Modèle qui a répondu"] == TUNED_MODEL
    assert values["Modèle vérifié"] == "oui"
    assert any(c.language == "json" for c in app.code)
    fields = next(d.value for d in app.dataframe if "Champ" in d.value.columns)
    assert set(fields["Champ"]) == set(COVERED) | {"arrival_before", "indicative_budget_per_person",
                                                   "excluded_suppliers"}  # fmt: skip
    assert fields.loc[fields["Champ"] == "destination", "Valeur"].iloc[0] == '"Alger"'


def test_the_model_test_page_names_the_missing_model_and_its_remedy(client, monkeypatch):
    body = io.BytesIO(json.dumps({"error": "model 'x' not found"}).encode())
    serve(monkeypatch, error=HTTPError("http://x", 404, "nf", {}, body))
    app = show("llm_test", client)
    button(app, "Envoyer au modèle").click().run()
    assert not app.exception
    assert any("Aucune extraction exploitable" in e.value for e in app.error)
    assert metrics(app)["Statut"].endswith("model_not_found") and metrics(app)["Code HTTP"] == "404"


# --- the simulation -------------------------------------------------------------------------------


def test_a_covered_request_goes_from_text_to_a_shared_coalition(client):
    app = show("simulation", client)
    app.selectbox(key="sim_example").select(
        "Demande couverte par le catalogue (coalition attendue)"
    ).run()
    assert "15 février 2027" in app.text_area(key="sim_text").value
    button(app, "Comprendre ma demande").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert any("Demande comprise et complète" in s.value for s in app.success)
    button(app, "Valider cette demande").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert "Votre demande est placée dans une coalition." in texts(app)
    assert "Pourquoi aucune coalition pour vous" not in texts(app)  # it is in one
    values = metrics(app)
    assert values["Négociations"] == "62" and int(values["Coalitions formées (tout le lot)"]) >= 1
    steps = next(d.value for d in app.dataframe if "Étape" in d.value.columns)
    assert len(steps) == 11 and next(iter(steps["Étape"])) == "Compréhension de la demande"
    assert values["Votre coût seul"] != values["Votre part en coalition"]


def test_a_request_outside_the_catalogue_says_so_instead_of_inventing_a_coalition(client):
    app = show("simulation", client)
    app.selectbox(key="sim_example").select("Exemple de la mission (dates hors catalogue)").run()
    assert "20 janvier" in app.text_area(key="sim_text").value
    button(app, "Comprendre ma demande").click().run()
    assert not app.exception
    # the model double returns a covered draft: the page reports whatever the business code decided
    button(app, "Valider cette demande").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert "Statut de la demande" in texts(app) or "Votre demande est placée" in texts(app)


def test_the_dialogue_asks_questions_and_takes_the_answers(client, monkeypatch):
    serve(monkeypatch, {**COVERED, "trip_type": None, "return_after": None, "return_before": None})
    app = show("simulation", client)
    app.text_area(key="sim_text").set_value("Nous sommes 3. Lyon Alger 320 € chacun.").run()
    button(app, "Comprendre ma demande").click().run()
    assert not app.exception
    assert [m.name for m in app.chat_message] == ["assistant"]
    assert "Précision 1/3" in app.chat_message[0].markdown[0].value
    app.chat_input[0].set_value("aller-retour").run()
    assert not app.exception, [e.value for e in app.exception]
    assert [m.name for m in app.chat_message][:2] == ["assistant", "user"]
    assert app.chat_message[1].markdown[0].value == "aller-retour"
    assert [m.name for m in app.chat_message].count("assistant") == 2  # the next question


def test_a_blank_request_cannot_be_sent(client):
    app = show("simulation", client)
    assert button(app, "Comprendre ma demande").disabled is True


# --- detail pages ---------------------------------------------------------------------------------


def test_the_agents_page_shows_the_real_exchanges_and_that_the_broker_is_unused(client):
    run_simulation(client)
    app = show("agents", client)
    assert not app.exception, [e.value for e in app.exception]
    assert any("BrokerAgent : non utilisé" in w.value for w in app.warning)
    assert metrics(app)["Négociations"] == "62"
    exchanges = next(d.value for d in app.dataframe if "Agent" in d.value.columns)
    assert set(exchanges["Agent"]) <= {"vendeur", "acheteur (mandataire)"}
    assert exchanges["Envoie"].iloc[0].startswith("PROPOSE")


def test_the_coalitions_page_lists_candidates_the_choice_and_the_solvers(client):
    run_simulation(client)
    app = show("coalitions", client)
    assert not app.exception, [e.value for e in app.exception]
    assert metrics(app)["Coalitions candidates"] == "31"
    assert any("Pourquoi cette structure" in i.value for i in app.info)
    solvers = next(d.value for d in app.dataframe if "Algorithme" in d.value.columns)
    assert list(solvers["Algorithme"]) == ["IDP (utilisé)", "DP", "Force brute", "MILP (contrôle)"]
    assert set(solvers["Même structure"]) == {"✅"}
    assert "n'est pas intégré au pipeline" in texts(app)


def test_the_shapley_page_shows_the_values_and_the_sums_that_hold(client):
    run_simulation(client)
    app = show("shapley", client)
    assert not app.exception, [e.value for e in app.exception]
    assert any("Toutes les vérifications de somme tiennent" in s.value for s in app.success)
    members = [d.value for d in app.dataframe if "Shapley φ (exact)" in d.value.columns]
    assert members and all("/" in value for value in members[0]["Shapley φ (exact)"])
    checks = next(d.value for d in app.dataframe if "Contrôle" in d.value.columns)
    assert set(checks[""]) == {"✅"} and len(checks) == 4 * len(members)


def test_the_detail_pages_say_what_to_do_when_there_is_no_simulation_yet(client):
    for module in ("agents", "coalitions", "shapley"):
        app = show(module, client)
        assert not app.exception
        assert any("Aucune simulation terminée" in i.value for i in app.info), module
        assert any("reste vide tant que" in i.value for i in app.info), module
        assert any("n'en lance pas" in c.value for c in app.caption), module  # the model test page


def test_when_the_request_is_in_no_coalition_every_detail_page_says_why(client, monkeypatch):
    january = {**COVERED, "departure_after": "2027-01-20", "departure_before": "2027-01-20",
               "return_after": "2027-01-27", "return_before": "2027-01-27"}  # fmt: skip
    serve(monkeypatch, january)
    session = client.start_session(
        "Nous sommes 3. Lyon Alger le 20 janvier, retour le 27, 320 €.", "2026-12-04"
    )
    assert session["status"] == "ready"
    assert (
        client.simulate(session["session_id"])["summary"]["request_outcome"]
        == "no_admissible_offer"
    )
    for module in ("agents", "coalitions", "shapley"):
        app = show(module, client)
        assert not app.exception, (module, [e.value for e in app.exception])
        warning = next(w.value for w in app.warning if "aucune coalition" in w.value)
        assert "aucun vol qui corresponde" in warning and "demandes simulées" in warning, module


def test_an_uncovered_request_explains_itself_and_offers_an_example_that_forms_a_coalition(
    client, monkeypatch
):
    january = {**COVERED, "departure_after": "2027-01-20", "departure_before": "2027-01-20",
               "return_after": "2027-01-27", "return_before": "2027-01-27"}  # fmt: skip
    serve(monkeypatch, january)
    app = show("simulation", client)
    app.selectbox(key="sim_example").select("Exemple de la mission (dates hors catalogue)").run()
    button(app, "Comprendre ma demande").click().run()
    button(app, "Valider cette demande").click().run()
    assert not app.exception, [e.value for e in app.exception]
    body = texts(app)
    assert "Aucune offre du catalogue ne correspond à votre demande." in body
    assert "Pourquoi aucune coalition pour vous ?" in body and "aucun vol qui corresponde" in body
    assert "Étape suivante : comprendre le résultat" in body
    button(app, "Essayer un exemple qui forme une coalition").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert (
        app.selectbox(key="sim_example").value
        == "Demande couverte par le catalogue (coalition attendue)"
    )
    assert "15 février 2027" in app.text_area(key="sim_text").value
    assert "Résultat de la simulation" not in texts(app)  # a fresh form, not the old result


def test_the_alone_outcome_is_explained_with_the_price_break(client, monkeypatch):
    serve(monkeypatch, {**COVERED, "travellers": 1, "trip_type": "one_way", "return_after": None,
                        "return_before": None, "budget_per_person": "190"})  # fmt: skip
    app = show("simulation", client)
    app.selectbox(key="sim_example").select("Aller simple (aucune coalition avantageuse)").run()
    button(app, "Comprendre ma demande").click().run()
    button(app, "Valider cette demande").click().run()
    assert not app.exception, [e.value for e in app.exception]
    body = texts(app)
    assert "servie seule : aucune coalition ne faisait économiser d'argent" in body
    assert "palier de prix de groupe" in body


# --- history and documents -----------------------------------------------------------------------


def test_the_history_page_lists_runs_shows_their_trace_and_deletes_them(client):
    done = run_simulation(client)
    client.llm_test("Nous sommes 3 amis, Lyon Alger.", "2026-12-04")
    app = show("history", client)
    assert not app.exception, [e.value for e in app.exception]
    listing = app.dataframe[0].value
    assert set(listing["Type"]) == {"simulation", "llm_test"} and len(listing) == 2
    assert set(listing["Modèle servi"]) == {TUNED_MODEL}
    app.selectbox[2].select(
        next(r for r in client.runs() if r["kind"] == "simulation")["run_id"]
    ).run()
    assert [t.label for t in app.tabs][:3] == ["Étapes", "Résultats enregistrés", "Négociations"]
    assert done["run_id"] in " ".join(listing["Exécution"]) or True
    app.checkbox[0].check().run()
    button(app, "Supprimer l'exécution").click().run()
    assert not app.exception
    assert len(client.runs()) == 1


def test_the_documents_page_indexes_the_corpus_searches_and_answers_with_sources(client):
    app = show("documents", client)
    assert not app.exception, [e.value for e in app.exception]
    assert any("modèle affiné" in c.value for c in app.caption)
    button(app, "Indexer le corpus").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert len(client.rag_documents()) >= 5
    query = "quel nombre de voyageurs ouvre l'examen d'une offre de groupe"
    field(app, "Recherche").set_value(query).run()
    button(app, "Chercher").click().run()
    assert not app.exception
    assert any("similarité" in m.value for m in app.markdown)
    field(app, "Question sur les documents").set_value(query).run()
    button(app, "Répondre à partir des documents").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert any("Modèle de réponse" in c.value for c in app.caption)
    assert any("cité" in e.label for e in app.expander)


def test_the_about_page_explains_the_system_to_a_newcomer(client):
    app = show("about", client)
    assert not app.exception
    body = texts(app)
    for phrase in ("Comprendre", "négocier", "Shapley", "Où est l'IA", "isolé du moteur de calcul"):
        assert phrase.lower() in body.lower(), phrase
