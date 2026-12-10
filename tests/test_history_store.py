"""SQLite history of the runs (final mission, P4)."""

import csv
import io
import json
import sqlite3

import pytest
from coalition_travel.infrastructure.history.sqlite_store import HistoryStore


@pytest.fixture
def store(tmp_path):
    return HistoryStore(tmp_path / "var" / "history.sqlite3")


def test_a_run_keeps_its_request_its_events_and_its_artifacts(store):
    run_id = store.create_run(
        "simulation", "Nous sommes trois", reference_date="2026-12-04", model_requested="m"
    )
    store.add_event(run_id, "extraction", duration_ms=12.5, payload={"model": "m"})
    store.add_event(run_id, "question", status="ok", payload={"kind": "missing_fields"})
    store.add_artifact(run_id, "raw_answer", {"content": "{}"})
    store.finish_run(
        run_id, "ok", summary={"saving": 173}, duration_ms=2000.0, model_served="m", error=None
    )
    run = store.get_run(run_id)
    assert (run["kind"], run["status"], run["request_text"]) == (
        "simulation",
        "ok",
        "Nous sommes trois",
    )
    assert (run["model_requested"], run["model_served"]) == ("m", "m")
    assert run["summary"] == {"saving": 173} and run["duration_ms"] == 2000.0
    assert [(e["seq"], e["step"]) for e in run["events"]] == [(1, "extraction"), (2, "question")]
    assert run["events"][0]["payload"] == {"model": "m"} and run["events"][0]["duration_ms"] == 12.5
    assert run["artifacts"] == {"raw_answer": {"content": "{}"}}
    assert store.get_artifact(run_id, "raw_answer") == {"content": "{}"}
    assert store.get_artifact(run_id, "absent") is None


def test_an_artifact_is_replaced_not_duplicated(store):
    run_id = store.create_run("llm_test", "x")
    store.add_artifact(run_id, "a", {"v": 1})
    store.add_artifact(run_id, "a", {"v": 2})
    assert store.get_run(run_id)["artifacts"] == {"a": {"v": 2}}


def test_runs_are_listed_newest_first_and_filtered_by_kind(store):
    first = store.create_run("llm_test", "a")
    second = store.create_run("simulation", "b")
    third = store.create_run("llm_test", "c")
    assert [r["run_id"] for r in store.list_runs()] == [third, second, first]
    assert [r["run_id"] for r in store.list_runs(kind="llm_test")] == [third, first]
    assert len(store.list_runs(limit=2)) == 2


def test_stats_count_runs_by_kind_and_status_and_name_the_last_one(store):
    done = store.create_run("simulation", "a")
    store.finish_run(done, "ok")
    failed = store.create_run("llm_test", "b")
    store.finish_run(failed, "error", error="Ollama injoignable")
    stats = store.stats()
    assert stats["runs"] == 2 and stats["events"] == 0
    assert stats["by_kind"] == {"simulation": {"ok": 1}, "llm_test": {"error": 1}}
    assert (
        stats["last_run"]["run_id"] == failed and stats["last_run"]["error"] == "Ollama injoignable"
    )


def test_an_empty_history_has_empty_stats(store):
    assert store.stats() == {"runs": 0, "events": 0, "by_kind": {}, "last_run": None}


def test_deleting_a_run_removes_everything_that_belongs_to_it(store):
    run_id = store.create_run("simulation", "secret request")
    store.add_event(run_id, "step")
    store.add_artifact(run_id, "doc", {"a": 1})
    assert store.delete_run(run_id) is True and store.delete_run(run_id) is False
    assert store.get_run(run_id) is None
    with sqlite3.connect(store.path) as db:  # nothing is left behind
        assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0


def test_unknown_kinds_and_statuses_are_refused(store):
    with pytest.raises(ValueError):
        store.create_run("other", "x")
    run_id = store.create_run("llm_test", "x")
    with pytest.raises(ValueError):
        store.finish_run(run_id, "great")


def test_the_json_export_holds_every_run_with_its_events(store):
    run_id = store.create_run("simulation", "é à ü « guillemets »")
    store.add_event(run_id, "extraction", payload={"model": "m"})
    document = json.loads(store.export_json())
    assert [r["run_id"] for r in document["runs"]] == [run_id]
    assert document["runs"][0]["request_text"] == "é à ü « guillemets »"
    assert document["runs"][0]["events"][0]["step"] == "extraction"
    assert [r["run_id"] for r in json.loads(store.export_json([run_id]))["runs"]] == [run_id]


def test_the_csv_exports_have_one_row_per_run_and_per_event(store):
    run_id = store.create_run("simulation", "demande, avec une virgule")
    store.add_event(run_id, "extraction", payload={"a": 1})
    store.add_event(run_id, "validation", status="ok")
    runs = list(csv.DictReader(io.StringIO(store.export_csv("runs"))))
    assert len(runs) == 1 and runs[0]["request_text"] == "demande, avec une virgule"
    events = list(csv.DictReader(io.StringIO(store.export_csv("events"))))
    assert [e["step"] for e in events] == ["extraction", "validation"]
    with pytest.raises(ValueError):
        store.export_csv("other")


def test_two_connections_write_at_the_same_time_without_loss(store):
    import threading

    run_id = store.create_run("simulation", "x")

    def write(label):
        for number in range(25):
            store.add_event(run_id, f"{label}-{number}")

    threads = [threading.Thread(target=write, args=(label,)) for label in "abcd"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    events = store.get_run(run_id)["events"]
    assert len(events) == 100 and [e["seq"] for e in events] == list(range(1, 101))
