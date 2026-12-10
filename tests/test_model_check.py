"""Model identity check (phase 2): fake Ollama servers and temporary artefacts only."""

import hashlib
import io
import json
import os
from urllib.error import URLError

import pytest
from coalition_travel.config import BASE_MODEL, TUNED_MODEL
from coalition_travel.infrastructure.llm import model_check as mc

BLOB = "ab" * 32
DIGEST = "cd" * 32
TEMPLATE = "{{ .Prompt }}"
FREEZE = {
    "ollama": {
        "name": TUNED_MODEL,
        "digest": DIGEST,
        "blob_sha256": BLOB,
        "template_sha256": hashlib.sha256(TEMPLATE.encode()).hexdigest(),
    }
}


def fake_ollama(*, models=None, template=TEMPLATE, blob=BLOB, version="0.40.16", show_ok=True):
    """A function with the signature of mc.http_json that behaves like an Ollama server."""
    tags = [{"name": n, "digest": d, "size": 4_683_075_297} for n, d in (models or {}).items()]

    def http(method, url, body, timeout):
        route = url.rsplit("/api/", 1)[1]
        if route == "version":
            return {"version": version}
        if route == "tags":
            return {"models": tags}
        if route == "show":
            if not show_ok:
                raise URLError("show unavailable")
            return {"template": template, "modelfile": f"FROM /x/blobs/sha256-{blob}\nTEMPLATE x"}
        if route == "ps":
            return {"models": [{"name": TUNED_MODEL + ":latest", "digest": DIGEST}]}
        raise AssertionError(route)

    return http


def check(model=TUNED_MODEL, http=None, freeze=FREEZE):
    return mc.check_model(model, "http://h:11434", freeze=freeze, http=http or fake_ollama())


def test_the_verified_tuned_model_may_claim_to_be_the_tuned_model():
    report = check(http=fake_ollama(models={TUNED_MODEL + ":latest": DIGEST}))
    assert report.status == mc.OK and report.ready
    assert report.identity == "verified" and report.claims_tuned_model
    assert [c.status for c in report.checks] == [mc.OK] * 5
    assert "vérifié" in report.message and report.remedy == ""
    assert report.digest == report.frozen_digest == DIGEST and report.server_version == "0.40.16"


def test_a_server_that_does_not_answer_is_reported_with_a_remedy_and_never_raises():
    def down(method, url, body, timeout):
        raise URLError(ConnectionRefusedError(61, "Connection refused"))

    report = check(http=down)
    assert (report.reachable, report.installed, report.ready) == (False, False, False)
    assert report.status == mc.ERROR and not report.claims_tuned_model
    assert "injoignable" in report.message and "ollama serve" in report.remedy
    assert "ConnectionRefusedError" in report.checks[0].detail


def test_a_missing_model_lists_what_is_installed_and_names_the_remedy():
    report = check(http=fake_ollama(models={BASE_MODEL: "ee" * 32}))
    assert report.reachable and not report.installed and not report.ready
    assert report.status == mc.ERROR and not report.claims_tuned_model
    assert report.installed_models == (BASE_MODEL,)
    assert "pas installé" in report.message and f"ollama create {TUNED_MODEL}" in report.remedy
    other = check("ghost:1b", http=fake_ollama(models={}))
    assert "ollama pull ghost:1b" in other.remedy


def test_a_different_digest_under_the_tuned_name_is_a_mismatch_never_a_claim():
    report = check(http=fake_ollama(models={TUNED_MODEL: "ff" * 32}))
    assert report.ready and report.identity == "mismatch" and not report.claims_tuned_model
    assert report.status == mc.ERROR and "PAS le modèle affiné" in report.message
    assert report.frozen_digest == DIGEST and "ollama create" in report.remedy


@pytest.mark.parametrize("what", ["template", "blob"])
def test_a_different_template_or_gguf_under_the_right_digest_is_a_mismatch(what):
    served = (
        fake_ollama(models={TUNED_MODEL: DIGEST}, template="autre")
        if what == "template"
        else fake_ollama(models={TUNED_MODEL: DIGEST}, blob="12" * 32)
    )
    report = check(http=served)
    assert report.identity == "mismatch" and not report.claims_tuned_model
    assert [c.name for c in report.checks if c.status == mc.ERROR] == [what]


def test_another_model_works_but_is_never_presented_as_the_tuned_one():
    report = check(BASE_MODEL, http=fake_ollama(models={BASE_MODEL: "ee" * 32}))
    assert report.ready and report.identity == "not_applicable"
    assert not report.claims_tuned_model and report.status == mc.WARNING
    assert f"OLLAMA_MODEL={TUNED_MODEL}" in report.remedy


def test_without_the_freeze_file_the_identity_cannot_be_verified():
    report = check(http=fake_ollama(models={TUNED_MODEL: DIGEST}), freeze={})
    assert report.ready and report.identity == "unverifiable" and not report.claims_tuned_model
    assert report.status == mc.WARNING


def test_an_unavailable_show_endpoint_is_skipped_not_hidden(monkeypatch):
    report = check(http=fake_ollama(models={TUNED_MODEL: DIGEST}, show_ok=False))
    assert [c.status for c in report.checks if c.name == "template"] == [mc.SKIPPED]
    assert report.identity == "verified"  # the digest alone matched, and the skip is visible


def test_the_report_is_json_serialisable_and_complete():
    payload = check(http=fake_ollama(models={TUNED_MODEL: DIGEST})).to_dict()
    json.dumps(payload)
    assert payload["claims_tuned_model"] is True and payload["status"] == "ok"
    assert {"model", "digest", "frozen_digest", "checks", "installed_models", "remedy"} <= set(
        payload
    )


def test_the_model_loaded_in_memory_is_found_with_its_digest():
    entry = mc.loaded_model(TUNED_MODEL, "http://h:11434", http=fake_ollama())
    assert entry["digest"] == DIGEST
    assert mc.loaded_model("autre", "http://h:11434", http=fake_ollama()) is None

    def down(method, url, body, timeout):
        raise URLError("down")

    assert mc.loaded_model(TUNED_MODEL, "http://h:11434", http=down) is None


# --- deep check -------------------------------------------------------------------------------


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def artefacts(tmp_path):
    gguf = b"GGUF" + b"\x01" * 100
    files = {"model-Q4_K_M.gguf": write(tmp_path / "bundle" / "model-Q4_K_M.gguf", gguf)}
    files["adapter_model.safetensors"] = write(tmp_path / "adapter_model.safetensors", b"w" * 50)
    files["adapter_config.json"] = write(tmp_path / "adapter_config.json", b"{}")
    files["Modelfile.finetuned"] = write(tmp_path / "bundle" / "Modelfile.finetuned", b"FROM x")
    blob = tmp_path / "blobs" / f"sha256-{files['model-Q4_K_M.gguf']['sha256']}"
    write(blob, gguf)
    os.link(tmp_path / "bundle" / "model-Q4_K_M.gguf", tmp_path / "model-Q4_K_M 1.gguf")
    return {"files": files, "bundle_dir": str(tmp_path / "bundle")}


def deep(tmp_path, frozen, progress=None):
    return {
        c.name: c
        for c in mc.deep_check(
            freeze=frozen,
            repo_root=tmp_path,
            ollama_blobs=tmp_path / "blobs",
            bundle=tmp_path / "bundle",
            progress=progress,
        )
    }


def test_deep_check_passes_when_every_copy_is_the_frozen_file(tmp_path):
    messages = []
    checks = deep(tmp_path, artefacts(tmp_path), progress=messages.append)
    wrong = {n: c for n, c in checks.items() if c.status not in (mc.OK, mc.SKIPPED)}
    assert wrong == {}
    assert all(checks[n].status == mc.OK for n in ("ollama_blob", "repo_gguf", "bundle_gguf"))
    # the repository file and the bundle file are hard links: the big file is hashed once
    hashed_gguf = [m for m in messages if "model-Q4_K_M" in m or m.startswith("SHA-256 de sha256-")]
    assert len(hashed_gguf) == 2  # the Ollama blob (another inode) + one of the two hard links


def test_deep_check_detects_a_modified_copy_with_the_same_size(tmp_path):
    frozen = artefacts(tmp_path)
    blob = tmp_path / "blobs" / f"sha256-{frozen['files']['model-Q4_K_M.gguf']['sha256']}"
    data = bytearray(blob.read_bytes())
    data[-1] ^= 0xFF
    blob.write_bytes(bytes(data))
    checks = deep(tmp_path, frozen)
    assert checks["ollama_blob"].status == mc.ERROR and "DIFFÉRENT" in checks["ollama_blob"].detail
    assert checks["bundle_gguf"].status == mc.OK


def test_deep_check_detects_a_truncated_or_zero_filled_gguf(tmp_path):
    frozen = artefacts(tmp_path)
    placeholder = tmp_path / "model-Q4_K_M.gguf"
    placeholder.write_bytes(b"\x00" * 64)  # the invalid placeholder found in the audit
    checks = [
        c
        for c in mc.deep_check(
            freeze=frozen,
            repo_root=tmp_path,
            ollama_blobs=tmp_path / "blobs",
            bundle=tmp_path / "bundle",
        )
        if c.name == "repo_gguf"
    ]
    assert sorted(c.status for c in checks) == [mc.ERROR, mc.OK]  # placeholder refused, real ok
    assert "octets" in next(c for c in checks if c.status == mc.ERROR).detail


def test_deep_check_reports_absent_artefacts_as_skipped_not_ok(tmp_path):
    frozen = artefacts(tmp_path)
    (tmp_path / "blobs" / f"sha256-{frozen['files']['model-Q4_K_M.gguf']['sha256']}").unlink()
    checks = deep(tmp_path, frozen)
    assert checks["ollama_blob"].status == mc.SKIPPED and "absent" in checks["ollama_blob"].detail


def test_deep_check_without_a_freeze_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "load_freeze", lambda path=mc.FREEZE_PATH: None)
    assert [c.status for c in mc.deep_check(repo_root=tmp_path)] == [mc.ERROR]


def test_deep_check_confirms_the_training_prompt_is_the_served_prompt(tmp_path):
    assert deep(tmp_path, artefacts(tmp_path))["prompt"].status == mc.OK


# --- command ------------------------------------------------------------------------------------


def test_the_command_exits_0_for_a_verified_model_and_1_for_an_absent_one(monkeypatch):
    monkeypatch.setattr(mc, "load_freeze", lambda path=mc.FREEZE_PATH: FREEZE)
    out = io.StringIO()
    code = mc.main([], out=out, http=fake_ollama(models={TUNED_MODEL: DIGEST}))
    assert code == 0 and "VÉRIFIÉE" in out.getvalue()
    out = io.StringIO()
    assert mc.main(["--json"], out=out, http=fake_ollama(models={})) == 1
    payload = json.loads(out.getvalue())
    assert payload["installed"] is False and payload["status"] == "error"


def test_the_command_can_check_another_model_and_url(monkeypatch):
    seen = []

    def http(method, url, body, timeout):
        seen.append(url)
        return fake_ollama(models={BASE_MODEL: "ee" * 32})(method, url, body, timeout)

    out = io.StringIO()
    code = mc.main(["--model", BASE_MODEL, "--host", "http://autre:1234"], out=out, http=http)
    assert code == 0 and all(u.startswith("http://autre:1234/api/") for u in seen)
    assert "ce n'est pas le modèle affiné" in out.getvalue()
