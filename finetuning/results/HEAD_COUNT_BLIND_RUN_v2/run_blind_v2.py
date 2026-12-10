"""Single, locked execution of the HEAD_COUNT v2 blind batch: deterministic reader only.

The script never reads the reference answers: it knows neither their path nor their name. No model is
involved. What the tested component does not produce (profiles, model output, model-proposed total,
`model_only` provenance, text of a question) is recorded as "non_applicable" and never invented.

Decision (D3). The reader decides nothing; the orchestrator derives the decision from the reading, and
reading a total is not the same fact as accepting it:
  value is None                              -> clarification_needed  (reason no_total)
  value is not None, ambiguous is False      -> accepted_from_text    (reason total_read)
  value is not None, ambiguous is not False  -> clarification_needed  (reason total_read_but_ambiguous)
The last line is fail-closed: only a literal False excludes ambiguity. The provenance is the reader's own
source whenever a total is read, an ambiguous one included, and is non_applicable when no total is read.

Scope of the `answer` mode. The two answer cases call read_total(text, answer=True): the reading mode of the
answers in which an isolated number is allowed (production's bare_number_allowed=True). They do not cover the
other production configuration (bare_number_allowed=False, several numeric questions in the same round),
which calls read_total(text) as the request mode does.

Inputs. Whatever the content of the cases file (bytes that are not UTF-8, JSON that is invalid or nested too
deeply, lines that are not objects, fields of the wrong type), the pre-flight refuses cleanly (exit 2) and
creates nothing; the same holds for a file that cannot be read.

Run once, after the explicit agreement of the user:
    <python> run_blind_v2.py --cases C --protocol P --run-dir D --on-error continue \\
        --expect-script-sha256 H --authorised-by-user

Error policy (decision D2). Reader-controlled code runs in exactly two places: the call to read_total, and the
reading, once each, of the three attributes of what it returned. Each place has its own handler and its own
kind of CASE error, archived with its stage; the independent cases that follow still run:
  reader_exception           read_total raised                                       (stage reader_call)
  reader_contract_violation  what it returned departs from the frozen Reading        (stage contract_check)
  result_extraction_error    reading an attribute of the returned object raised      (stage extraction)
Everything else is orchestrator code working on plain values. An exception there is an orchestrator_error,
never a case error: the entry is archived with the reader's raw output and the run STOPS (status aborted), so
that a systematic defect of the orchestrator cannot pass for a series of independent reader errors.
  - A process interruption (SIGINT, SIGTERM, SIGHUP) or an anomaly that compromises the integrity of the
    run STOPS the program and archives the partial state. Integrity means: both lock markers present and
    unchanged, inputs equal to the two validated reference files (their hashes are frozen in this script),
    frozen code and orchestrator source unchanged, the inventory of loaded project modules strictly equal to
    the one recorded at launch (no module changed, vanished or appeared), and the raw outputs file holding
    exactly what was written (a running SHA-256 of the bytes). It is checked before every case, once more
    after the last case, and once more when the archive is written, where every archived entry must also
    have the expected structure and agree with its own reading. The two markers are checked again as the
    archive is opened and just before it is closed: one that disappeared, changed or cannot be read is
    recorded as an integrity anomaly, and stays recorded even if the marker is back by the second check.
  - The archive is written whatever it holds: an entry that is malformed, incomplete or unexpected, an
    unreadable raw file, text that UTF-8 cannot encode, are reported as anomalies, never as exceptions.
  - The lock is created before the first call to the reader and is never deleted: whatever the outcome,
    no rerun is possible. The external marker is created first, by exclusive creation.

Final status and exit code (2 and 3 are refusals before any case: failed pre-flight, already launched):
  completed                    0   every case ran once, in file order, without any case error
  stopped_after_error          4   --on-error stop: stopped after the first case error
  aborted_integrity            5   an integrity check failed
  completed_with_case_errors   6   every case ran once, in file order; some ended in an archived case error
  aborted                      7   the orchestrator itself failed unexpectedly
  interrupted                130   a signal; the partial state is archived
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/Users/mac/Desktop/technique-ia-tp")
SCRIPT = Path(__file__).resolve()
JOURNAL = REPO / "finetuning/results/EVALUATION_JOURNAL.md"
FROZEN_ENTRY = "Code sous test du lot aveugle"
PROJECT_ROOT = REPO / "Multi-Agent"
CODE_FILES = {
    "head_count.py": PROJECT_ROOT / "coalition_travel/application/head_count.py",
    "clarification.py": PROJECT_ROOT / "coalition_travel/application/clarification.py",
}
EXPECTED_CASES = 60
# The two reference files, frozen as validated: the pre-flight refuses any other file (no command-line override).
EXPECTED_CASES_SHA256 = "c8f3c7c18034c7d5cffadeaa96f454d9e3e3e1971a71d8b65f45130bbc2384c6"
EXPECTED_PROTOCOL_SHA256 = "6b556cd30a6a855395c91e741245f0832c31347d53e99e57f3a9d7907d63b131"
EXPECTED_ANSWER_IDS = ["HC2-059", "HC2-060"]
EXPECTED_IDS = [f"HC2-{number:03d}" for number in range(1, EXPECTED_CASES + 1)]
EXPECTED_MODES = ["answer" if identifier in EXPECTED_ANSWER_IDS else "request" for identifier in EXPECTED_IDS]
# The contract of a reading is the frozen definition of Reading in head_count.py (class Reading and the Source
# literal). The pre-flight checks that the frozen file still says exactly this, so it is not this script's invention.
READING_CONTRACT = {
    "fields": {"value": "int | None", "source": "Source | None", "ambiguous": "bool"},
    "sources": ("explicit", "derived"),
}
READING_FIELDS = tuple(READING_CONTRACT["fields"])
CASE_ERROR_KINDS = ("reader_exception", "reader_contract_violation", "result_extraction_error")
NOT_APPLICABLE = "non_applicable"
SIGNALS = ("SIGINT", "SIGTERM", "SIGHUP")
EXIT_PREFLIGHT, EXIT_REFUSED = 2, 3
EXIT_CODES = {
    "completed": 0,
    "stopped_after_error": 4,
    "aborted_integrity": 5,
    "completed_with_case_errors": 6,
    "aborted": 7,
    "interrupted": 130,
}
STATUS_MEANING = {
    "completed": "tous les cas exécutés une fois, dans l'ordre, sans erreur propre à un cas",
    "completed_with_case_errors": "tous les cas exécutés une fois, dans l'ordre ; certains cas ont une erreur propre, archivée",
    "stopped_after_error": "arrêt à la première erreur propre à un cas (politique stop)",
    "aborted_integrity": "anomalie d'intégrité ; état partiel archivé",
    "aborted": "défaillance inattendue de l'orchestrateur, dont une erreur interne dans le traitement d'un cas ; état partiel archivé",
    "interrupted": "interruption par signal ; état partiel archivé",
}
# Decision D1: one call per mode, the same reader as the production paths (request text / clarification answer).
CALLS = {"request": "read_total(text)", "answer": "read_total(text, answer=True)"}
ANSWER_MODE_SCOPE = (
    "the answer cases call read_total(text, answer=True): the reading mode of the answers in which an isolated "
    "number is allowed (production's bare_number_allowed=True: the clarification round whose only numeric question "
    "is the head count, and the confirmation round). They do not cover the other production configuration "
    "(bare_number_allowed=False, several numeric questions in the same round), which calls read_total(text) "
    "as the request mode does."
)
# Decision D3: the reader decides nothing, the orchestrator derives the decision from the reading.
DECISION_RULE = (
    "no total read -> clarification_needed; total read and ambiguous is False -> accepted_from_text; "
    "total read but ambiguous is not False -> clarification_needed, its reading and provenance still recorded "
    "(the loop would ask 'Combien de personnes voyagent ?')"
)
PROVENANCE_RULE = "the reader's own source whenever a total is read, an ambiguous one included; otherwise non_applicable"
NOT_APPLICABLE_FIELDS = (
    "profiles",
    "model_output",
    "model_total",
    "provenance_model_only",
    "clarification_question_text",
    "exit_code",
)
# What an archived entry must look like (checked when the archive is written, and by the unit tests).
ENTRY_KEYS = frozenset({"id", "mode", "text", "call", "started_at_utc", "reading", "provenance", "decision", "decision_reason", "error", "reader_duration_ms", "case_duration_ms", *NOT_APPLICABLE_FIELDS})
ERROR_KEYS = frozenset({"kind", "stage", "type", "message", "traceback"})
ERROR_STAGES = {"reader_exception": "reader_call", "result_extraction_error": "extraction", "reader_contract_violation": "contract_check", "orchestrator_error": "orchestration"}


class Refused(Exception):
    """The run must not start; ``code`` is the exit status."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


class IntegrityError(Exception):
    """An anomaly that compromises the run: the program stops."""


class OrchestratorError(Exception):
    """An exception in the orchestrator's own processing of a case: never a case error, the run stops."""


class Terminated(BaseException):
    """A signal turned into an exception, so that the partial state can be archived."""


def _terminate(signum, frame):
    raise Terminated


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_sha256(path: Path) -> str:
    """For the archive only: a file that cannot be read is recorded as such instead of stopping the archiving."""
    try:
        return sha256_file(path)
    except OSError:
        return "unreadable"


def error_text(error: BaseException) -> str:
    try:
        return str(error)
    except Exception:  # an exception whose own message cannot be rendered is still just an exception
        return f"<{type(error).__name__}: message unavailable>"


def put(path: Path, text: str) -> None:
    """Write a report file. Text that came from the archive may hold what UTF-8 cannot encode (a lone surrogate): it is
    written as an escape, never as an exception."""
    path.write_text(text, encoding="utf-8", errors="backslashreplace")


# --- checks before the lock: no reader is called and no case is processed ---------------------------------


def frozen_code_hashes(journal: Path) -> dict[str, str]:
    entry = next(
        (line for line in journal.read_text(encoding="utf-8").splitlines() if FROZEN_ENTRY in line), None
    )
    if entry is None:
        raise Refused("the journal has no frozen-code entry", EXIT_PREFLIGHT)
    found = dict(re.findall(r"`(head_count\.py|clarification\.py)` SHA-256 `([0-9a-f]{64})`", entry))
    if set(found) != set(CODE_FILES):
        raise Refused("the journal entry does not give both full SHA-256", EXIT_PREFLIGHT)
    return found


def frozen_reading_contract(path: Path) -> dict:
    """The contract of a reading, read from the frozen definition itself (class Reading and the Source literal)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Reading"]
        aliases = [node for node in tree.body if isinstance(node, ast.Assign) and [t.id for t in node.targets if isinstance(t, ast.Name)] == ["Source"]]
        fields = {item.target.id: ast.unparse(item.annotation) for item in classes[0].body if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)}
        members = aliases[0].value.slice
        literals = members.elts if isinstance(members, ast.Tuple) else [members]
        return {"fields": fields, "sources": tuple(item.value for item in literals if isinstance(item, ast.Constant))}
    except (SyntaxError, IndexError, AttributeError):
        raise Refused("the frozen file does not define Reading and Source in the expected way", EXIT_PREFLIGHT) from None


def validate_cases(path: Path) -> tuple[list[dict], list[str]]:
    """Whatever the content of the file, this returns the problems it finds and never raises on that content: the
    types of id, mode and text are checked before they are used as dictionary keys or set members."""
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as error:
        return [], [f"the cases file is not valid UTF-8 ({error.reason} at byte {error.start})"]
    problems: list[str] = []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if len(lines) != EXPECTED_CASES:
        problems.append(f"{len(lines)} lines instead of {EXPECTED_CASES}")
    records = []
    for number, line in enumerate(lines, start=1):
        try:
            record = json.loads(line)
        except (ValueError, RecursionError) as error:
            problems.append(f"line {number}: invalid JSON ({type(error).__name__})")
            continue
        if not isinstance(record, dict) or set(record) != {"id", "mode", "text"}:
            problems.append(f"line {number}: keys are not exactly id, mode, text")
            continue
        if not all(isinstance(record[key], str) for key in ("id", "mode", "text")):
            problems.append(f"line {number}: id, mode and text must all be strings")
            continue
        if record["mode"] not in CALLS:
            problems.append(f"line {number}: unknown mode {record['mode'][:40]!r}")
        if not record["text"].strip():
            problems.append(f"line {number}: text must not be empty")
        records.append(record)
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids):
        problems.append("identifiers are not unique")
    return records, problems


def preflight(cases: Path, protocol: Path, journal: Path) -> dict:
    facts: dict = {"cases_sha256": sha256_file(cases), "protocol_sha256": sha256_file(protocol)}
    records, problems = validate_cases(cases)
    for label, found, expected in (("cases", facts["cases_sha256"], EXPECTED_CASES_SHA256), ("protocol", facts["protocol_sha256"], EXPECTED_PROTOCOL_SHA256)):
        if found != expected:
            problems.append(f"the {label} file (sha256 {found}) is not the validated one (sha256 {expected})")
    if [record.get("id") for record in records] != EXPECTED_IDS:
        problems.append(f"the identifiers are not exactly {EXPECTED_IDS[0]} to {EXPECTED_IDS[-1]}, in this order")
    if [record.get("mode") for record in records] != EXPECTED_MODES:
        problems.append(f"the modes are not request for every case except answer for {EXPECTED_ANSWER_IDS}")
    frozen = frozen_code_hashes(journal)
    facts["frozen_code_sha256"] = frozen
    facts["code_sha256_before"] = {name: sha256_file(path) for name, path in CODE_FILES.items()}
    problems += [f"{name} differs from the frozen version" for name in CODE_FILES if facts["code_sha256_before"][name] != frozen[name]]
    contract = frozen_reading_contract(CODE_FILES["head_count.py"])
    if contract != READING_CONTRACT:
        problems.append(f"the frozen definition of Reading {contract} differs from the contract this script validates {READING_CONTRACT}")
    facts["records"], facts["problems"] = records, problems
    return facts


def import_reader():
    """Import the reader and prove that it is the frozen file. Importing runs no case."""
    spec = importlib.util.find_spec("coalition_travel.application.head_count")
    if spec is None or Path(spec.origin).resolve() != CODE_FILES["head_count.py"].resolve():
        raise Refused("the importable head_count module is not the frozen file", EXIT_PREFLIGHT)
    from coalition_travel.application.head_count import read_total

    if Path(read_total.__code__.co_filename).resolve() != CODE_FILES["head_count.py"].resolve():
        raise Refused("read_total does not come from the frozen file", EXIT_PREFLIGHT)
    return read_total


def production_readers() -> dict:
    read_total = import_reader()
    return {"request": lambda text: read_total(text), "answer": lambda text: read_total(text, answer=True)}


_RESOLVED_ORIGINS: dict = {}


def resolved_origin(origin) -> Path | None:
    """The resolved path of a module file, None when it has no usable one. Memoised: the guard inventories
    sys.modules before every case, and resolving several hundred paths each time would be wasted work."""
    try:
        if origin not in _RESOLVED_ORIGINS:
            _RESOLVED_ORIGINS[origin] = Path(origin).resolve() if origin else None
        return _RESOLVED_ORIGINS[origin]
    except (TypeError, ValueError, OSError):
        return None  # a module without a usable file path is not a project module


def loaded_project_modules(strict: bool = True) -> dict[str, str]:
    """SHA-256 of every project module loaded in this process: the reader's dependencies, for traceability."""
    root, found = PROJECT_ROOT.resolve(), {}
    prefix = str(root) + os.sep
    for module in list(sys.modules.values()):
        path = resolved_origin(getattr(module, "__file__", None))
        if path is not None and str(path).startswith(prefix):
            found[str(path.relative_to(root))] = sha256_file(path) if strict else safe_sha256(path)
    return dict(sorted(found.items()))


def module_differences(before: dict, after: dict) -> list[str]:
    """Project modules that changed, vanished or appeared between two inventories; empty when they are equal."""
    if after == before:
        return []
    return (
        [f"project module {name} changed" for name in before if name in after and after[name] != before[name]]
        + [f"project module {name} disappeared" for name in before if name not in after]
        + [f"project module {name} appeared" for name in after if name not in before]
    )


# --- the lock -----------------------------------------------------------------------------------------------


def external_marker(run_dir: Path) -> Path:
    """The second marker lives beside the run directory: deleting the directory does not unlock a rerun."""
    return run_dir.parent / f".{run_dir.name}.LAUNCHED"


def acquire_lock(run_dir: Path, payload: dict) -> tuple[Path, Path, str]:
    """Exclusive creation of two markers holding the same text: the external one FIRST, then the one inside
    the run directory. Returns both paths and the SHA-256 of that text, which is checked before every case.
    A failure after the first marker leaves the experiment counted as launched. Nothing is ever deleted."""
    lock, marker = run_dir / "LAUNCH_LOCK.json", external_marker(run_dir)
    for existing in (marker, lock, run_dir / "raw_outputs.jsonl", run_dir / "metadata.json"):
        if existing.exists():
            raise Refused(f"already launched: {existing} exists. The experiment is single-run.", EXIT_REFUSED)
    run_dir.mkdir(parents=True, exist_ok=True)  # not a marker: if this fails, nothing is claimed
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    for path in (marker, lock):
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError as error:
            raise Refused(f"already launched: {path} exists.", EXIT_REFUSED) from error
        except Exception as error:  # any failure from the first marker on: say so, whatever its type
            raise Refused(f"cannot create {path.name}: {type(error).__name__}: {error}. If the external marker exists, the experiment counts as launched.", EXIT_REFUSED) from error
    return lock, marker, hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_guard(lock: Path, marker: Path, claim_sha: str, facts: dict):
    """Called before every case and once after the last one. Whatever compromises the run raises IntegrityError."""

    def current(path: Path) -> str:
        try:
            return sha256_file(path)
        except OSError as error:
            raise IntegrityError(f"cannot read {path.name}: {error}") from error

    def guard() -> None:
        for label, path in (("external marker", marker), ("lock", lock)):
            if not path.exists():
                raise IntegrityError(f"the {label} disappeared: {path.name}")
            if current(path) != claim_sha:
                raise IntegrityError(f"the {label} content changed: {path.name}")
        if current(SCRIPT) != facts["script_sha256"]:
            raise IntegrityError("the orchestrator source changed during the run")
        if current(facts["cases_path"]) != facts["cases_sha256"]:
            raise IntegrityError("the cases file changed during the run")
        if current(facts["protocol_path"]) != facts["protocol_sha256"]:
            raise IntegrityError("the protocol file changed during the run")
        for name, path in CODE_FILES.items():
            if current(path) != facts["frozen_code_sha256"][name]:
                raise IntegrityError(f"{name} differs from the frozen version")
        try:
            modules_now = loaded_project_modules()
        except OSError as error:
            raise IntegrityError(f"cannot read a loaded project module: {error}") from error
        differences = module_differences(facts["loaded_modules_sha256"], modules_now)
        if differences:  # strict equality of the whole inventory: one that changed, vanished or appeared all stop the run
            raise IntegrityError("; ".join(differences) + " during the run")
        raw = facts["raw_state"]
        if not raw["path"].exists():
            raise IntegrityError("the raw outputs file disappeared")
        if current(raw["path"]) != raw["sha256"]:
            raise IntegrityError("the raw outputs file does not hold exactly what was written (altered, truncated or appended to)")

    return guard


# --- the run --------------------------------------------------------------------------------------------------


MISSING = object()


def case_error(kind: str, stage: str, error: BaseException) -> dict:
    return {"kind": kind, "stage": stage, "type": type(error).__name__, "message": error_text(error), "traceback": "".join(traceback.format_exception(error))}


def contract_violations(value, source, ambiguous) -> list[str]:
    """What, in the three fields of a returned reading, departs from the frozen definition of Reading: value is an
    int or None, source is one of the Source literals or None, ambiguous is a bool. Only `type(x) is T` and exact
    str comparisons are used, so no code of the reader's objects runs here. A bool is not accepted as an int: a head
    count is never a truth value."""
    problems = []
    if value is not None and type(value) is not int:
        problems.append(f"value is a {type(value).__name__}, not an int or None")
    if source is not None and not (type(source) is str and source in READING_CONTRACT["sources"]):
        shown = repr(source[:40]) if type(source) is str else f"a {type(source).__name__}"
        problems.append(f"source is {shown}, not one of {READING_CONTRACT['sources']} or None")
    if type(ambiguous) is not bool:
        problems.append(f"ambiguous is a {type(ambiguous).__name__}, not a bool")
    return problems


def decide(value, ambiguous) -> tuple[str, str]:
    """The decision and its reason, from the plain values of a validated reading. Reading a total and accepting
    it are two different facts: the provenance stays recorded for any total that is read, but only a total whose
    ambiguity is excluded is accepted. Fail-closed: only a literal False excludes ambiguity."""
    if value is None:
        return "clarification_needed", "no_total"
    if ambiguous is False:
        return "accepted_from_text", "total_read"
    return "clarification_needed", "total_read_but_ambiguous"


def entry_problems(entry) -> list[str]:
    """Structure and internal consistency of one archived entry, judged from the entry alone. Never raises, whatever
    the entry holds (it may come from a raw file that was altered)."""
    if not isinstance(entry, dict):
        return ["the entry is not an object"]
    if set(entry) != ENTRY_KEYS:
        return [f"keys differ from the expected ones: missing {sorted(ENTRY_KEYS - set(entry))}, unexpected {sorted(set(entry) - ENTRY_KEYS)}"]
    problems = []
    if not all(type(entry[key]) is str for key in ("id", "mode", "text", "call", "started_at_utc")):
        problems.append("id, mode, text, call and started_at_utc must be strings")
    elif entry["mode"] not in CALLS or entry["call"] != CALLS[entry["mode"]]:
        problems.append("mode is unknown or does not match the call")
    if any(entry[field] != NOT_APPLICABLE for field in NOT_APPLICABLE_FIELDS):
        problems.append("a field that is not applicable to this experiment is filled")
    durations = (entry["reader_duration_ms"], entry["case_duration_ms"])
    if not all(type(duration) is float and duration >= 0 for duration in durations):
        problems.append("reader_duration_ms and case_duration_ms must be non-negative floats")
    elif durations[0] > durations[1]:
        problems.append("the reader duration exceeds the total duration of the case")
    error, reading = entry["error"], entry["reading"]
    if error is None:
        if not (isinstance(reading, dict) and set(reading) == {"value", "source", "ambiguous"}):
            problems.append("reading is not an object with exactly value, source and ambiguous")
        else:
            found = contract_violations(reading["value"], reading["source"], reading["ambiguous"])
            problems += [f"reading: {text}" for text in found]
            if not found:
                if entry["provenance"] != (reading["source"] if reading["value"] is not None else NOT_APPLICABLE):
                    problems.append("provenance does not follow the reading")
                if (entry["decision"], entry["decision_reason"]) != decide(reading["value"], reading["ambiguous"]):
                    problems.append("decision and reason do not follow the reading")
    else:
        if not (isinstance(error, dict) and set(error) == ERROR_KEYS):
            problems.append("error is not an object with exactly kind, stage, type, message and traceback")
        elif type(error["kind"]) is not str or error["kind"] not in ERROR_STAGES or ERROR_STAGES[error["kind"]] != error["stage"]:
            problems.append("error kind and stage do not match")
        elif not all(type(error[key]) is str for key in ("type", "message")) or not (error["traceback"] is None or type(error["traceback"]) is str):
            problems.append("error type, message and traceback must be strings")
        if entry["provenance"] != NOT_APPLICABLE or entry["decision"] is not None or entry["decision_reason"] is not None:
            problems.append("an entry in error carries a provenance, a decision or a reason")
        if reading is not None and not (isinstance(error, dict) and error.get("kind") == "orchestrator_error"):
            problems.append("an entry in error carries a reading (only an orchestrator error keeps the raw one)")
    return problems


def run_case(record: dict, readers: dict) -> dict:
    """One case, one call chosen by its mode. Reader-controlled code runs in exactly two places, each with its own
    handler and its own kind of case error (the next cases still run): the call itself, and the reading, once each,
    of the three attributes of what it returned. The type contract is then checked with `type(x) is T` only, and
    the rest is orchestrator code on plain values: an exception there is an orchestrator_error, archived with the
    reader's raw output, and the run stops (see execute)."""
    began_case = time.perf_counter_ns()
    mode = record["mode"]
    entry = {
        "id": record["id"],
        "mode": mode,
        "text": record["text"],
        "call": CALLS[mode],
        "started_at_utc": now(),
        "reading": None,
        "provenance": NOT_APPLICABLE,
        "decision": None,
        "decision_reason": None,
        "error": None,
        "reader_duration_ms": None,
        "case_duration_ms": None,
        **{field: NOT_APPLICABLE for field in NOT_APPLICABLE_FIELDS},
    }
    failure = None
    began_reader = time.perf_counter_ns()
    try:
        reading = readers[mode](record["text"])
    except Exception as error:  # the reader raised: an error of this case, the next cases still run
        reading, failure = None, case_error("reader_exception", "reader_call", error)
    entry["reader_duration_ms"] = (time.perf_counter_ns() - began_reader) / 1e6
    values = ()
    if failure is None:
        try:
            returned_type = type(reading).__name__
            values = tuple(getattr(reading, name, MISSING) for name in READING_FIELDS)
        except Exception as error:  # an attribute of the returned object raised: an error of this case
            failure = case_error("result_extraction_error", "extraction", error)
    try:
        if failure is None:
            absent = [name for name, found in zip(READING_FIELDS, values) if found is MISSING]
            problems = [f"the reader returned a {returned_type}, which has no {name}" for name in absent] or contract_violations(*values)
            if problems:
                failure = {"kind": "reader_contract_violation", "stage": "contract_check", "type": "ReaderContractViolation", "message": "; ".join(problems), "traceback": None}
        if failure is None:
            value, source, ambiguous = values
            entry["reading"] = {"value": value, "source": source, "ambiguous": ambiguous}
            entry["provenance"] = source if value is not None else NOT_APPLICABLE
            entry["decision"], entry["decision_reason"] = decide(value, ambiguous)
        else:
            entry["error"] = failure
        json.dumps(entry, ensure_ascii=False)  # the entry must be archivable
    except Exception as error:  # orchestrator code on plain values: never an error of the case
        entry["provenance"], entry["decision"], entry["decision_reason"] = NOT_APPLICABLE, None, None
        entry["error"] = case_error("orchestrator_error", "orchestration", error)
    entry["case_duration_ms"] = (time.perf_counter_ns() - began_case) / 1e6
    return entry


def execute(records: list[dict], readers: dict, raw_path: Path, on_error: str, log, guard, progress: dict) -> str:
    """Each case exactly once, in file order; each result is written and synced before the next case. The exact bytes
    written are folded into a running SHA-256 that the guard compares with the file before every case."""
    state, running = progress["raw"], hashlib.sha256()
    with raw_path.open("ab") as raw:
        for record in records:
            progress["current"] = record["id"]
            guard()
            entry = run_case(record, readers)
            line = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
            raw.write(line)
            raw.flush()
            os.fsync(raw.fileno())
            running.update(line)
            state["sha256"] = running.hexdigest()
            error = entry["error"]
            label = "ORCHESTRATOR ERROR" if error and error["kind"] == "orchestrator_error" else "CASE ERROR"
            outcome = f"{label} {error['kind']} ({error['type']}) at {error['stage']}" if error else f"value={entry['reading']['value']}"
            log(f"{record['id']} ({record['mode']}): {outcome}")
            if error and error["kind"] == "orchestrator_error":  # archived above with the reader's raw output; never a case error
                raise OrchestratorError(f"{record['id']}: {error['type']}: {error['message']} (stage {error['stage']})")
            if error and on_error == "stop":
                return "stopped_after_error"
    return "completed"


# --- the archive ----------------------------------------------------------------------------------------------


def log(run_dir: Path, message: str) -> None:
    line = f"[{now()}] {message}"
    with (run_dir / "execution.log").open("a", encoding="utf-8", errors="backslashreplace") as handle:
        handle.write(line + "\n")
    try:
        print(line, flush=True)
    except (OSError, UnicodeError):  # a closed or broken terminal, or text it cannot encode, must not stop a single-shot run: the log file is the record
        pass


def load_raw(path: Path) -> tuple[list[dict], int]:
    """The entries of the raw file (JSON objects only), and the number of other lines: a write cut short, an alteration.
    Lines end with a line feed only, as written: str.splitlines() would also cut at U+0085, U+2028 and U+2029, which
    json.dumps(ensure_ascii=False) writes unescaped inside a text."""
    entries, damaged = [], 0
    if path.exists():
        try:
            lines = path.read_bytes().decode("utf-8", errors="replace").split("\n")
        except OSError:  # a directory, no permission: the digest check reports it, there is nothing to read
            return entries, damaged
        for line in lines:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except (ValueError, RecursionError):
                damaged += 1
                continue
            if isinstance(entry, dict):
                entries.append(entry)
            else:
                damaged += 1
    return entries, damaged


def write_metadata(run: dict, **state) -> None:
    record = {**run["payload"], "lock_sha256": run["claim_sha"], "started_at_utc": run["started"], **state}
    put(run["dir"] / "metadata.json", json.dumps(record, indent=2, ensure_ascii=False) + "\n")


def archive_script(run: dict) -> None:
    """The archive keeps the exact script that ran, and the copy is checked at once against the approved hash."""
    copy = run["dir"] / "run_blind_v2.py"
    if not copy.exists():
        copy.write_bytes(SCRIPT.read_bytes())
    run["archived_copy_sha"] = sha256_file(copy)
    if run["archived_copy_sha"] != run["script_sha"]:
        raise IntegrityError("the archived copy of the orchestrator does not have the approved hash")


def integrity_differences(facts: dict, script_sha: str, code_after: dict, inputs_after: dict, modules_after: dict, script_after: str, copy_after: str, raw_after: str) -> list[str]:
    """Everything that is not exactly as it was at launch, or as it was written; empty if nothing changed. The loaded
    project modules are compared as whole inventories: one that changed, vanished or appeared all count."""
    found = [f"frozen code {name} changed" for name, digest in code_after.items() if digest != facts["code_sha256_before"][name]]
    expected_inputs = {"cases": facts["cases_sha256"], "protocol": facts["protocol_sha256"]}
    found += [f"input {name} changed" for name, digest in inputs_after.items() if digest != expected_inputs[name]]
    found += module_differences(facts["loaded_modules_sha256"], modules_after)
    if script_after != script_sha:
        found.append("the orchestrator source changed")
    if copy_after != script_sha:
        found.append("the archived copy of the orchestrator does not have the approved hash")
    if raw_after != facts["raw_state"]["sha256"]:
        found.append("the raw outputs file does not hold exactly what was written")
    return found


def accepted_while_ambiguous(entries: list[dict]) -> list[str]:
    """Ids of the entries accepted although the ambiguity of their reading is not excluded. Always empty."""
    return [entry["id"] for entry in entries if entry["error"] is None and entry["reading"]["ambiguous"] is not False and entry["decision"] == "accepted_from_text"]


def describe(entries: list[dict], damaged: int) -> str:
    """Counts of observed outputs only. No expected answer is used anywhere."""
    ok = [entry for entry in entries if entry["error"] is None]
    provenance = Counter(entry["provenance"] for entry in ok)
    decisions = Counter(entry["decision"] for entry in ok)
    reasons = Counter(entry["decision_reason"] for entry in ok)
    ambiguous = [entry["id"] for entry in ok if entry["reading"]["value"] is None and entry["reading"]["ambiguous"] is not False]
    silent = [entry["id"] for entry in ok if entry["reading"]["value"] is None and entry["reading"]["ambiguous"] is False]
    read_but_ambiguous = [entry["id"] for entry in ok if entry["reading"]["value"] is not None and entry["reading"]["ambiguous"] is not False]
    derived = [entry["id"] for entry in ok if entry["provenance"] == "derived"]
    errors = [entry["id"] for entry in entries if entry["error"] and entry["error"]["kind"] in CASE_ERROR_KINDS]
    kinds = Counter(entry["error"]["kind"] for entry in entries if entry["error"] and entry["error"]["kind"] in CASE_ERROR_KINDS)
    orchestrator = [entry["id"] for entry in entries if entry["error"] and entry["error"]["kind"] == "orchestrator_error"]
    reader_ms = [entry["reader_duration_ms"] for entry in entries]
    case_ms = [entry["case_duration_ms"] for entry in entries]
    other = {key: count for key, count in provenance.items() if key not in ("explicit", "derived", NOT_APPLICABLE)}
    return "\n".join(
        [
            "## B. Comportement observé (sorties du lecteur seulement)",
            "",
            f"- cas par mode : {dict(Counter(entry['mode'] for entry in entries))}",
            f"- provenance `explicit` : {provenance.get('explicit', 0)} ; `derived` : {provenance.get('derived', 0)} ; autre valeur renvoyée : {other or 'aucune'}",
            f"- provenance non applicable (aucun total renvoyé, donc aucune provenance calculée) : {provenance.get(NOT_APPLICABLE, 0)}",
            f"- provenance `model_only` : {NOT_APPLICABLE} (aucun total proposé par un modèle n'est fourni au composant testé)",
            f"- décisions dérivées : {dict(decisions)} (règle : {DECISION_RULE})",
            f"- raisons de décision : {dict(reasons)}",
            f"- abstentions avec indicateur d'ambiguïté (lectures concurrentes, aucun total) : {len(ambiguous)}",
            f"- abstentions sans ambiguïté signalée (rien lu) : {len(silent)}",
            f"- total lu mais ambiguïté non exclue (provenance enregistrée, non accepté) : {len(read_but_ambiguous)}",
            f"- erreurs propres à des cas, archivées : {len(errors)}, par nature : {dict(kinds) or 'aucune'}",
            f"- erreur interne de l'orchestrateur (arrête le lot) : {orchestrator or 'aucune'}",
            f"- lignes brutes illisibles : {damaged}",
            f"- durée de l'appel au lecteur par cas (ms) : médiane {statistics.median(reader_ms):.3f}, maximum {max(reader_ms):.3f}",
            f"- durée totale de traitement par cas (ms) : médiane {statistics.median(case_ms):.3f}, maximum {max(case_ms):.3f}",
            "- champs non applicables, consignés comme tels : profils, sortie de modèle, total proposé par un modèle, provenance `model_only`, texte de la question de clarification, code de sortie par cas",
            "",
            "## C. Cas à examiner après ouverture du référentiel (choisis d'après les sorties, sans deviner les réponses attendues)",
            "",
            f"- erreurs propres à des cas : {errors or 'aucune'}",
            f"- lectures ambiguës : {ambiguous or 'aucune'}",
            f"- abstentions silencieuses : {silent or 'aucune'}",
            f"- total lu mais non accepté, ambiguïté non exclue : {read_but_ambiguous or 'aucun'}",
            f"- totaux lus par déduction (`derived`) : {derived or 'aucun'}",
            f"- cas en mode `answer` : {[entry['id'] for entry in entries if entry['mode'] == 'answer']}",
        ]
    )


def git(*args: str) -> str:
    try:
        result = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), *args], capture_output=True, text=True, check=False)
        return result.stdout.strip()
    except OSError:
        return "indisponible"


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def identifier(entry: dict) -> str:
    """How an archived entry is named in a report: its id when that is a string (shortened), else only the type of what
    the id holds. A nested or oversized value is never rendered."""
    value = entry.get("id")
    return value[:40] if type(value) is str else f"<{type(value).__name__}>"


def marker_differences(run: dict) -> list[str]:
    """The two markers as they are now against the text they were created with: one that disappeared, changed or cannot
    be read is an integrity anomaly. Never raises: it is called while the archive is being written."""
    found = []
    for label, path in (("external marker", run["marker"]), ("lock", run["lock"])):
        try:
            if not path.exists():
                found.append(f"the {label} disappeared: {path.name}")
            elif sha256_file(path) != run["claim_sha"]:
                found.append(f"the {label} content changed: {path.name}")
        except OSError as error:
            found.append(f"the {label} cannot be read: {path.name}: {error}")
    return found


def write_archive(run: dict, status: str, note: str | None, markers: list[str]) -> tuple[str, str | None]:
    """Settle the final status from the archive itself, then write the descriptive files (the archive is closed by
    seal_archive). `markers` are the differences already found in the two markers. Whatever the raw file holds, this
    reports it and does not raise. Nothing here calls the reader or reads a reference."""
    run_dir, facts, script_sha = run["dir"], run["facts"], run["script_sha"]
    raw_path = run_dir / "raw_outputs.jsonl"
    entries, damaged = load_raw(raw_path)
    structure = [f"{identifier(entry)}: {problem}" for entry in entries for problem in entry_problems(entry)]
    if damaged:
        structure.append(f"{damaged} line(s) of the raw file are not JSON objects")
    well_formed = [entry for entry in entries if not entry_problems(entry)]
    try:
        statistics_text = describe(well_formed, damaged) if well_formed else "## B. Aucune sortie exploitable."
    except Exception as error:  # a defect in the statistics must not stop the archive from being closed: it is reported
        statistics_text = f"## B. Statistiques indisponibles : {type(error).__name__}"
        structure.append(f"the statistics could not be generated ({type(error).__name__})")
    case_errors = [entry["id"] for entry in well_formed if entry["error"] and entry["error"]["kind"] in CASE_ERROR_KINDS]
    orchestrator_errors = [entry["id"] for entry in well_formed if entry["error"] and entry["error"]["kind"] == "orchestrator_error"]
    wrongly_accepted = accepted_while_ambiguous(well_formed)
    code_after = {name: safe_sha256(path) for name, path in CODE_FILES.items()}
    inputs_after = {"cases": safe_sha256(facts["cases_path"]), "protocol": safe_sha256(facts["protocol_path"])}
    modules_after = loaded_project_modules(strict=False)
    script_after = safe_sha256(SCRIPT)
    copy_after = safe_sha256(run_dir / "run_blind_v2.py")
    raw_after = safe_sha256(raw_path)
    differences = integrity_differences(facts, script_sha, code_after, inputs_after, modules_after, script_after, copy_after, raw_after) + markers
    unchanged = not differences
    in_order = damaged == 0 and [entry.get("id") for entry in entries] == [record["id"] for record in facts["records"]]
    if status in ("completed", "stopped_after_error") and not unchanged:
        status, note = "aborted_integrity", f"frozen code, inputs, loaded modules, orchestrator, raw outputs or markers changed after the final check: {differences}"
    elif status in ("completed", "stopped_after_error") and structure:
        status, note = "aborted_integrity", f"the archive holds malformed entries: {structure[:5]}"
    elif status in ("completed", "stopped_after_error") and wrongly_accepted:
        status, note = "aborted_integrity", f"an entry whose ambiguity is not excluded was accepted: {wrongly_accepted}"
    elif status == "completed" and not in_order:
        status, note = "aborted_integrity", "the archive does not hold every case once, in file order"
    elif status == "completed" and case_errors:
        status = "completed_with_case_errors"
    finished = now()
    log(run_dir, f"finished: status={status}" + (f" ({note})" if note else ""))
    write_metadata(
        run,
        status=status,
        cases_executed=len(entries),
        case_errors=case_errors,
        orchestrator_errors=orchestrator_errors,
        interruption_or_anomaly=note,
        finished_at_utc=finished,
        archive_in_order=in_order,
        ambiguous_accepted=wrongly_accepted,
        integrity_unchanged=unchanged,
        integrity_differences=differences,
        archive_structure_problems=structure[:20],
        raw_outputs_sha256_expected=facts["raw_state"]["sha256"],
        raw_outputs_sha256_after=raw_after,
        code_sha256_after=code_after,
        orchestrator_sha256_after=script_after,
        archived_copy_sha256=copy_after,
    )
    put(
        run_dir / "input_hashes.txt",
        f"{facts['cases_sha256']}  {facts['cases_path'].name} (avant)\n{facts['protocol_sha256']}  {facts['protocol_path'].name} (avant)\n"
        f"{inputs_after['cases']}  {facts['cases_path'].name} (après)\n{inputs_after['protocol']}  {facts['protocol_path'].name} (après)\n",
    )
    put(
        run_dir / "code_hashes.txt",
        "".join(f"{facts['frozen_code_sha256'][name]}  {name} (figé dans le journal)\n" for name in CODE_FILES)
        + "".join(f"{digest}  {name} (avant)\n" for name, digest in facts["code_sha256_before"].items())
        + "".join(f"{digest}  {name} (après)\n" for name, digest in code_after.items())
        + f"{script_sha}  run_blind_v2.py (orchestrateur, approuvé)\n"
        + f"{script_after}  run_blind_v2.py (orchestrateur, source après)\n"
        + f"{copy_after}  run_blind_v2.py (copie archivée)\n"
        + "".join(f"{digest}  {name} (module du projet chargé, avant)\n" for name, digest in facts["loaded_modules_sha256"].items())
        + "".join(f"{digest}  {name} (module du projet chargé, après)\n" for name, digest in modules_after.items()),
    )
    put(
        run_dir / "environment.txt",
        "\n".join(
            [
                f"python {sys.version.split()[0]} ({sys.executable})",
                f"platform {platform.platform()}",
                f"pydantic {package_version('pydantic')}",
                f"git commit {git('rev-parse', 'HEAD')} (branche {git('branch', '--show-current')}); fichiers modifiés sous Multi-Agent et tests : {len(git('status', '--porcelain', '--', 'Multi-Agent', 'tests').splitlines())}",
                f"modèle : {NOT_APPLICABLE} ; paramètres de génération : {NOT_APPLICABLE} (lecteur déterministe seul)",
            ]
        )
        + "\n",
    )
    summary = [
        "# Résumé descriptif de l'exécution : lot aveugle HEAD_COUNT v2 (aucune comparaison avec le référentiel)",
        "",
        "## A. Intégrité de l'expérience",
        "",
        f"- statut final : {status} ({STATUS_MEANING[status]})" + (f" ; anomalie : {note}" if note else ""),
        f"- cas prévus : {EXPECTED_CASES} ; cas archivés : {len(entries)} ; une fois chacun, dans l'ordre du fichier : {in_order}",
        f"- erreurs propres à des cas (archivées, le lot a continué) : {len(case_errors)} {case_errors or ''}",
        f"- erreur interne de l'orchestrateur (arrête le lot) : {orchestrator_errors or 'aucune'}",
        f"- aucune lecture à ambiguïté non exclue n'a été acceptée : {not wrongly_accepted}",
        f"- structure et cohérence de chacune des entrées archivées conformes : {not structure}" + (f" ; écarts : {structure[:5]}" if structure else ""),
        f"- empreintes du code figé, des entrées, de l'orchestrateur (source et copie archivée), ensemble des modules chargés (égalité stricte) et fichier des sorties brutes identiques à ce qui était attendu : {unchanged}" + (f" ; écarts : {differences}" if differences else ""),
        "- aucune relance : le marqueur extérieur et le verrou `LAUNCH_LOCK.json` ont été créés avant le premier appel, vérifiés avant chaque cas et après le dernier, et ne sont pas supprimés",
        f"- marqueur extérieur et verrou intacts à l'ouverture de l'archive et juste avant sa clôture : {not markers}" + (f" ; écarts : {markers}" if markers else ""),
        "",
        statistics_text,
        "",
        "## D. Limites",
        "",
        "- les cas sont adversariaux et ont été conçus pendant le développement par un modèle ;",
        "- leur passage ne démontre pas une généralisation à des demandes réelles inédites ;",
        "- le lot n'est pas un benchmark indépendant ;",
        "- aucune conclusion sur l'exactitude ne peut être tirée avant la comparaison ultérieure au référentiel ;",
        "- seul le lecteur déterministe est évalué : la provenance `model_only` et les profils ne sont pas exercés ;",
        f"- les {len(EXPECTED_ANSWER_IDS)} cas `answer` ({', '.join(EXPECTED_ANSWER_IDS)}) exercent `read_total(text, answer=True)`, le mode de lecture des réponses où un nombre isolé est autorisé (`bare_number_allowed=True` en production) ; ils ne couvrent pas les autres configurations de `bare_number_allowed` en production.",
    ]
    put(run_dir / "execution_summary.md", "\n".join(summary) + "\n")
    return status, note


def seal_archive(run_dir: Path) -> None:
    """Close the archive: the hash of every file, then every file read-only. Nothing is written after this."""
    put(run_dir / "archive_hashes.txt", "\n".join(f"{safe_sha256(path)}  {path.name}" for path in sorted(run_dir.iterdir()) if path.is_file() and path.name != "archive_hashes.txt") + "\n")
    for path in run_dir.iterdir():
        if path.is_file():
            path.chmod(0o444)


def finalise(run: dict, status: str, note: str | None) -> tuple[str, str | None]:
    """Close the archive. The two markers are checked as it is opened and again just before it is closed: an anomaly
    seen at either moment is recorded, and stays recorded even if the marker is back by the other."""
    markers = marker_differences(run)  # first check: nothing has been read or written yet
    settled = write_archive(run, status, note, markers)
    late = [difference for difference in marker_differences(run) if difference not in markers]  # last check, before closing
    if late:
        log(run["dir"], f"the markers changed while the archive was being written: {late}")
        settled = write_archive(run, status, note, markers + late)
    seal_archive(run["dir"])
    return settled


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--on-error", choices=("continue", "stop"), required=True, help="no default: the policy is chosen explicitly")
    parser.add_argument("--expect-script-sha256", required=True, help="the hash of the reviewed version of this script")
    parser.add_argument("--authorised-by-user", action="store_true", help="only after the explicit agreement")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, readers: dict | None = None) -> int:
    """`readers` is a hook for the sandbox tests; the command line cannot set it."""
    args = parse_args(argv)
    if not args.authorised_by_user:
        print("REFUSED: the explicit agreement of the user is required (--authorised-by-user).", file=sys.stderr)
        return EXIT_REFUSED
    for name in SIGNALS:
        signal.signal(getattr(signal, name), _terminate)
    run_dir = args.run_dir
    try:
        script_sha = sha256_file(SCRIPT)
        if script_sha != args.expect_script_sha256:
            raise Refused(f"this script ({script_sha}) is not the reviewed version ({args.expect_script_sha256})", EXIT_PREFLIGHT)
        facts = preflight(args.cases, args.protocol, JOURNAL)
        if facts["problems"]:
            raise Refused("pre-flight failed: " + "; ".join(facts["problems"]), EXIT_PREFLIGHT)
        facts["cases_path"], facts["protocol_path"] = args.cases, args.protocol
        facts["script_sha256"] = script_sha
        readers = readers if readers is not None else production_readers()
        facts["loaded_modules_sha256"] = loaded_project_modules()
        payload = {
            "launched_at_utc": now(),
            "configuration": {
                "experiment": "HEAD_COUNT_BLIND_v2",
                "scope": "deterministic reader (read_total) only: no model, no profiles, no model-proposed total",
                "calls": CALLS,
                "decision_rule": DECISION_RULE,
                "provenance_rule": PROVENANCE_RULE,
                "answer_mode_scope": ANSWER_MODE_SCOPE,
                "reading_contract": READING_CONTRACT,
                "on_error": args.on_error,
                "cases_expected": EXPECTED_CASES,
                "model": NOT_APPLICABLE,
                "generation_parameters": NOT_APPLICABLE,
            },
            "inputs_sha256": {"cases": facts["cases_sha256"], "protocol": facts["protocol_sha256"]},
            "inputs_sha256_frozen_in_script": {"cases": EXPECTED_CASES_SHA256, "protocol": EXPECTED_PROTOCOL_SHA256},
            "code_sha256": facts["code_sha256_before"],
            "loaded_project_modules_sha256": facts["loaded_modules_sha256"],
            "orchestrator_sha256": script_sha,
            "note": "this marker is created before the first call to the reader and is never deleted",
        }
        lock, marker, claim_sha = acquire_lock(run_dir, payload)  # from here on, nothing can be run twice
    except Refused as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return refusal.code
    except (KeyboardInterrupt, Terminated):
        print("INTERRUPTED before any case was run. If the external marker or LAUNCH_LOCK.json exists, the experiment counts as launched.", file=sys.stderr)
        return EXIT_CODES["interrupted"]
    except Exception as error:  # anything else before the claim (acquire_lock turns every later failure into Refused): refuse cleanly
        print(f"REFUSED (nothing was claimed): {type(error).__name__}: {error_text(error)}", file=sys.stderr)
        return EXIT_PREFLIGHT

    run = {"dir": run_dir, "facts": facts, "payload": payload, "script_sha": script_sha, "claim_sha": claim_sha, "started": now(), "lock": lock, "marker": marker}
    raw_path = run_dir / "raw_outputs.jsonl"
    progress = {"current": None, "raw": {"path": raw_path, "sha256": hashlib.sha256(b"").hexdigest()}}
    facts["raw_state"] = progress["raw"]  # what the raw file must hold: updated after every write, checked before every case
    status, note = "aborted", None
    try:
        archive_script(run)
        write_metadata(run, status="running", cases_executed=0, case_errors=[], interruption_or_anomaly=None, finished_at_utc=None, code_sha256_after=None, archived_copy_sha256=run["archived_copy_sha"])
        log(run_dir, f"launched; external marker {marker.name}, lock {lock}; {EXPECTED_CASES} cases; on_error={args.on_error}")
        guard = make_guard(lock, marker, claim_sha, facts)
        status = execute(facts["records"], readers, raw_path, args.on_error, lambda message: log(run_dir, message), guard, progress)
        progress["current"] = "end of batch"
        guard()  # final check: no ending is declared before the markers, the inputs and the code have been verified again
    except (KeyboardInterrupt, Terminated):
        status, note = "interrupted", f"interrupted by a signal at {progress['current']}"
    except IntegrityError as error:
        status, note = "aborted_integrity", f"{error} (at {progress['current']})"
    except BaseException as error:  # the lock stays, the partial state is archived, nothing is retried
        status, note = "aborted", f"{type(error).__name__}: {error_text(error)} (at {progress['current']})"
    for name in SIGNALS:  # the archive is written without being interrupted
        signal.signal(getattr(signal, name), signal.SIG_IGN)
    status, note = finalise(run, status, note)
    return EXIT_CODES[status]


if __name__ == "__main__":
    sys.exit(main())
