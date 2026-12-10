"""The Kaggle kit (finetuning/kaggle/) after the real 7B run of 2026-12-06.

That run trained for 2 h 30 and wrote its GGUF, then the export script crashed reading the file
back: the output folder ``/kaggle/working/gguf`` sits next to ``export_gguf.py``, so a bare
``import gguf`` imported that folder as an empty namespace package. No ``export_report.json`` was
written, and the interactive session lost every file when it ended. These tests keep both failures
out: the header check survives such a folder, a failed check still leaves a report that says so, the
llama.cpp commit is pinned, and the notebook refuses a full run in an interactive session and prints
what was produced. They need neither torch, nor network, nor llama.cpp.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

KIT = Path(__file__).resolve().parents[1] / "finetuning" / "kaggle"
NOTEBOOK = KIT / "qlora_kaggle.ipynb"

pytestmark = pytest.mark.skipif(
    not (KIT / "export_gguf.py").is_file(), reason="the finetuning kit is not in this checkout"
)

FAKE_GGUF_PY = """\
class _Field:
    def __init__(self, text):
        self.parts = [text.encode()]
        self.data = [0]


class GGUFReader:
    def __init__(self, path):
        self.fields = {"general.architecture": _Field("qwen2")}
        self.tensors = [object()] * 339
"""

# Run the way Kaggle runs the script: by path, so its folder is first on sys.path.
DRIVER = """\
import importlib.util
import json
import sys
from pathlib import Path

module_file, llama, target = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("export_gguf", module_file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print(json.dumps(module.inspect_gguf(Path(target), Path(llama))))
"""

BARE_IMPORT = "from gguf import GGUFReader\n"


def load_export():
    spec = importlib.util.spec_from_file_location("export_gguf_under_test", KIT / "export_gguf.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def kaggle_like_layout(tmp_path: Path) -> tuple[Path, Path, Path]:
    """/kaggle/working/{script, gguf/model} and a llama.cpp checkout that ships gguf-py."""
    working = tmp_path / "working"
    (working / "gguf").mkdir(parents=True)
    model = working / "gguf" / "model-Q4_K_M.gguf"
    model.write_bytes(b"GGUF" + bytes(64))
    package = tmp_path / "llama.cpp" / "gguf-py" / "gguf"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(FAKE_GGUF_PY)
    return working, tmp_path / "llama.cpp", model


def run_without_site(script: Path, *args: Path | str, cwd: Path) -> subprocess.CompletedProcess:
    """``python -S``: no site-packages, so no pip-installed gguf (as on Kaggle)."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    command = [sys.executable, "-S", str(script), *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True, cwd=cwd, env=env, check=False)


# --- the header check ---------------------------------------------------------------------------


def test_premise_a_folder_named_gguf_beside_the_script_breaks_a_bare_import(tmp_path):
    # Documents the failure of 2026-12-06 and keeps the next test meaningful.
    working, _, _ = kaggle_like_layout(tmp_path)
    script = working / "bare.py"
    script.write_text(BARE_IMPORT)
    result = run_without_site(script, cwd=tmp_path)
    assert result.returncode != 0
    assert "cannot import name 'GGUFReader' from 'gguf' (unknown location)" in result.stderr


def test_header_check_survives_the_output_folder_named_gguf(tmp_path):
    working, llama, model = kaggle_like_layout(tmp_path)
    driver = working / "driver.py"
    driver.write_text(DRIVER)
    result = run_without_site(driver, KIT / "export_gguf.py", llama, model, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    info = json.loads(result.stdout)
    assert info["architecture"] == "qwen2"
    assert info["tensors"] == 339


# --- the report ---------------------------------------------------------------------------------


def fake_toolchain(module, monkeypatch, inspect):
    """Replace everything heavy: the file is 'quantised' by writing bytes."""

    def fake_run(cmd, **kwargs):
        if cmd[0] == sys.executable:  # the converter writes the bf16 file
            Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"bf16")
        else:  # llama-quantize <in> <out> <type>
            Path(cmd[2]).write_bytes(b"GGUF" + bytes(100))

    def fake_merge(base, adapter, merged_dir, cache, **kwargs):
        merged_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(module, "run", fake_run)
    monkeypatch.setattr(module, "llama_cpp_checkout", lambda directory, ref: "f" * 40)
    monkeypatch.setattr(module, "merge", fake_merge)
    monkeypatch.setattr(module, "build_quantize", lambda llama: Path("llama-quantize"))
    monkeypatch.setattr(module, "inspect_gguf", inspect)


def export_args() -> argparse.Namespace:
    return argparse.Namespace(llama_cpp_dir=None, llama_ref="x", quant="Q4_K_M", free_cache=False)


def run_export(module, tmp_path):
    out, work = tmp_path / "out", tmp_path / "work"
    out.mkdir()
    work.mkdir()
    report = module.export(export_args(), "base", tmp_path / "adapter", out, work, None, False)
    return out, report


def test_report_exists_and_says_so_when_the_header_cannot_be_read(tmp_path, monkeypatch):
    module = load_export()

    def broken(path, llama, expect_arch="qwen2"):
        raise ImportError("cannot import name 'GGUFReader' from 'gguf' (unknown location)")

    fake_toolchain(module, monkeypatch, broken)
    out, report = run_export(module, tmp_path)
    model = out / "model-Q4_K_M.gguf"
    written = json.loads((out / "export_report.json").read_text())
    entry = written["gguf"]["model-Q4_K_M.gguf"]
    assert report["inspection"].startswith("FAILED: ImportError")
    assert written["inspection"] == report["inspection"]
    assert entry["sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert entry["size_bytes"] == model.stat().st_size == 104
    assert written["llama_cpp"] == "f" * 40


def test_a_wrong_architecture_is_recorded_as_a_failed_check(tmp_path, monkeypatch):
    module = load_export()

    def wrong(path, llama, expect_arch="qwen2"):
        raise SystemExit("model-Q4_K_M.gguf: architecture 'llama', expected 'qwen2'")

    fake_toolchain(module, monkeypatch, wrong)
    out, report = run_export(module, tmp_path)
    assert report["inspection"].startswith("FAILED: SystemExit")
    assert (
        "architecture 'llama'" in json.loads((out / "export_report.json").read_text())["inspection"]
    )


def test_report_is_complete_when_the_header_check_passes(tmp_path, monkeypatch):
    module = load_export()
    info = {"architecture": "qwen2", "tensors": 339, "size_gb": 0.0}
    fake_toolchain(module, monkeypatch, lambda path, llama, expect_arch="qwen2": info)
    out, report = run_export(module, tmp_path)
    entry = json.loads((out / "export_report.json").read_text())["gguf"]["model-Q4_K_M.gguf"]
    assert report["inspection"] == "ok"
    assert entry["architecture"] == "qwen2"
    assert entry["tensors"] == 339
    assert len(entry["sha256"]) == 64


def run_main(module, monkeypatch, root, inspection):
    adapter = root / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    seen = {}

    def fake_export(args, base, adapter_dir, out, work, cache, check):
        seen["llama_ref"] = args.llama_ref
        entry = {"sha256": "0" * 64, "size_bytes": 5, "size_gb": 4.4}
        return {"llama_cpp": "f" * 40, "gguf": {"m.gguf": entry}, "inspection": inspection}

    monkeypatch.setattr(module, "export", fake_export)
    argv = ["--adapter", str(adapter), "--out", str(root / "out"), "--work", str(root / "work")]
    code = module.main(argv)
    return code, json.loads((root / "out" / "export_report.json").read_text()), seen


def test_exit_code_is_zero_after_a_good_check_and_three_after_a_failed_one(tmp_path, monkeypatch):
    module = load_export()
    code, report, seen = run_main(module, monkeypatch, tmp_path / "good", "ok")
    assert code == 0
    assert report["adapter_sha256"] == hashlib.sha256(b"adapter").hexdigest()
    assert seen["llama_ref"] == module.LLAMA_CPP_COMMIT
    code, report, _ = run_main(module, monkeypatch, tmp_path / "bad", "FAILED: ImportError: x")
    assert code == 3
    assert report["inspection"] == "FAILED: ImportError: x"
    assert report["adapter_sha256"]  # the report is completed even then


# --- llama.cpp is taken at a pinned commit ------------------------------------------------------


def recording_git(module, monkeypatch, head, unfetchable=None):
    """Record the git commands; fetching the ref ``unfetchable`` fails, as when GitHub refuses it."""
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        if "fetch" in cmd and cmd[-1] == unfetchable:
            raise subprocess.CalledProcessError(128, cmd)

    monkeypatch.setattr(module, "run", fake_run)
    monkeypatch.setattr(
        module.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=head + "\n")
    )
    return commands


def test_the_default_llama_cpp_ref_is_a_full_commit_id():
    module = load_export()
    assert module.is_commit(module.LLAMA_CPP_COMMIT)
    assert module.LLAMA_CPP_COMMIT.startswith("8e821c72")  # the commit of the 2026-12-06 export
    assert not module.is_commit("master")
    assert not module.is_commit("8e821c7")


def test_a_commit_is_fetched_not_cloned(tmp_path, monkeypatch):
    module = load_export()
    commit = module.LLAMA_CPP_COMMIT
    commands = recording_git(module, monkeypatch, commit)
    assert module.llama_cpp_checkout(tmp_path / "llama.cpp", commit) == commit
    verbs = [cmd[3] if cmd[:2] == ["git", "-C"] else cmd[1] for cmd in commands]
    assert verbs == ["init", "fetch", "checkout"]
    assert ["--depth", "1", module.LLAMA_CPP, commit] == commands[1][4:8]
    assert not any("clone" in cmd for cmd in commands)


def test_an_unfetchable_commit_falls_back_to_master_with_a_warning(tmp_path, monkeypatch, capsys):
    module = load_export()
    commit = module.LLAMA_CPP_COMMIT
    commands = recording_git(module, monkeypatch, "a" * 40, unfetchable=commit)
    module.llama_cpp_checkout(tmp_path / "llama.cpp", commit)
    fetched = [cmd[-1] for cmd in commands if "fetch" in cmd]
    assert fetched == [commit, "master"]
    out = capsys.readouterr().out
    assert "could not be fetched" in out
    assert "not the pinned commit" in out


def test_a_branch_is_still_cloned(tmp_path, monkeypatch):
    module = load_export()
    commands = recording_git(module, monkeypatch, "b" * 40)
    module.llama_cpp_checkout(tmp_path / "llama.cpp", "master")
    assert commands[0][:4] == ["git", "clone", "--depth", "1"]
    assert "--branch" not in commands[0]


# --- the notebook -------------------------------------------------------------------------------


def cell_source(cell_id: str) -> str:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "".join(next(c for c in notebook["cells"] if c["id"] == cell_id)["source"])


def test_the_notebook_is_the_one_the_builder_makes():
    result = subprocess.run(
        [sys.executable, str(KIT / "build_notebook.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_the_notebook_embeds_the_current_export_script():
    embedded = cell_source("script-export").split("\n", 1)[1]
    # a notebook cell source carries no final newline: the file's last one is the only difference
    assert embedded + "\n" == (KIT / "export_gguf.py").read_text(encoding="utf-8")


def run_runtype(monkeypatch, capsys, run_type, mode, allow):
    if run_type is None:
        monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    else:
        monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", run_type)
    namespace = {"MODE": mode, "ALLOW_INTERACTIVE": allow}
    exec(compile(cell_source("runtype"), "runtype", "exec"), namespace)  # noqa: S102
    return capsys.readouterr().out


def test_a_full_run_is_refused_in_an_interactive_session(monkeypatch, capsys):
    with pytest.raises(SystemExit) as refusal:
        run_runtype(monkeypatch, capsys, "Interactive", "full", False)
    assert "Save & Run All" in str(refusal.value)
    assert "ALLOW_INTERACTIVE" in str(refusal.value)


@pytest.mark.parametrize(
    ("run_type", "mode", "allow", "warns"),
    [
        ("Interactive", "full", True, True),  # explicitly allowed: warned, not refused
        ("Interactive", "smoke", False, True),  # short test: warned
        ("Interactive", "export", False, True),
        ("Batch", "full", False, False),  # Save & Run All: nothing to say
        (None, "full", False, False),  # unknown: never blocks
        ("SomethingElse", "full", False, False),  # a value we do not know: never blocks
    ],
)
def test_only_an_interactive_full_run_is_refused(monkeypatch, capsys, run_type, mode, allow, warns):
    out = run_runtype(monkeypatch, capsys, run_type, mode, allow)
    assert ("ATTENTION" in out) is warns
    assert "Mode d'exécution Kaggle" in out


def run_package(monkeypatch, capsys, work, mode="full", run_type="Batch"):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", run_type)
    listed = []
    namespace = {
        "MODE": mode,
        "SEED": 0,
        "WORK": str(work),
        "sh": lambda command, check=True: listed.append(command) or 0,
    }
    exec(compile(cell_source("package"), "package", "exec"), namespace)  # noqa: S102
    return capsys.readouterr().out


def finished_run(work: Path, *, model=True, report=True, inspection="ok"):
    run = work / "run"
    (run / "adapter").mkdir(parents=True)
    (run / "RUN_OK").write_text("ok\n")
    (run / "adapter" / "adapter_model.safetensors").write_bytes(b"adapter-weights")
    generation = {
        "examples": 60,
        "valid_json": 60,
        "exact_match": 55,
        "field_accuracy": {"origin": 0.983, "currency": 1.0},
        "first_failures": [
            {"index": 18, "problem": "wrong fields ['departure_after']", "output": '{"a":1}'},
            {"index": 58, "problem": "wrong fields ['destination']", "output": '{"b":2}'},
        ],
    }
    summary = {
        "wall_minutes": 149.6,
        "steps": 237,
        "epochs_done": 3.0,
        "stopped_by_time_limit": False,
        "eval_loss_first": 1.2481,
        "eval_loss_best": 0.0034,
        "peak_gpu_gb": 8.8,
        "best_checkpoint": "c",
        "generation_check": generation,
    }
    (run / "run_summary.json").write_text(json.dumps(summary))
    (work / "gguf").mkdir()
    if model:
        (work / "gguf" / "model-Q4_K_M.gguf").write_bytes(b"GGUF" + bytes(2000))
    if report:
        (work / "gguf" / "export_report.json").write_text(json.dumps({"inspection": inspection}))


def test_the_last_cell_prints_every_failure_and_the_exact_size_and_sha256(
    monkeypatch, capsys, tmp_path
):
    finished_run(tmp_path)
    out = run_package(monkeypatch, capsys, tmp_path)
    model = tmp_path / "gguf" / "model-Q4_K_M.gguf"
    assert "JSON valide 60/60" in out
    assert "réponse exacte 55/60" in out
    assert "{'origin': 0.983}" in out  # only the imperfect fields
    assert "échec  18" in out
    assert "échec  58" in out  # nothing is cut mid-way any more
    assert f"{model.stat().st_size:,} octets" in out
    assert hashlib.sha256(model.read_bytes()).hexdigest() in out
    zipped = tmp_path / "coalition_ft_seed0.zip"
    assert zipped.is_file()
    assert hashlib.sha256(zipped.read_bytes()).hexdigest() in out
    assert "Contrôle de l'en-tête GGUF : ok" in out
    assert "A TELECHARGER (onglet Output de la version)" in out


def test_the_last_cell_says_when_the_report_or_the_model_is_missing(monkeypatch, capsys, tmp_path):
    no_report = tmp_path / "no_report"
    no_report.mkdir()
    finished_run(no_report, report=False)
    out = run_package(monkeypatch, capsys, no_report)
    assert "rapport absent" in out
    assert "ABSENT" in out  # the report line of the list
    no_model = tmp_path / "no_model"
    no_model.mkdir()
    finished_run(no_model, model=False, report=False)
    out = run_package(monkeypatch, capsys, no_model)
    assert "EXPORT ABSENT" in out
    assert "MODE = 'export'" in out


def test_the_last_cell_tells_an_interactive_user_to_download_now(monkeypatch, capsys, tmp_path):
    finished_run(tmp_path)
    out = run_package(monkeypatch, capsys, tmp_path, run_type="Interactive")
    assert "INTERACTIF : télécharge MAINTENANT" in out
    assert "A TELECHARGER" not in out
