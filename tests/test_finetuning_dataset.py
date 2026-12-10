"""Fine-tuning dataset 0.2.1: no invented head count, and the frozen files do not move.

Dataset 0.2.0 had 26 profile examples (train 19, validation 3, test 4) whose sentence gave only the
size of an exceptional group ("2 d'entre nous", "l'un de nous") while the label carried the total
and the size of the rest of the group: numbers the text never wrote, learned as inventions. 0.2.1
regenerates exactly those texts, adds a gate that re-reads the text, and freezes the data files
(finetuning/dataset_freeze.json). These tests keep the gate sharp and the freeze real. They need
neither a model nor the network; the checks on files skip when the dataset is not in the checkout.
"""

import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
FINETUNING = ROOT / "finetuning"
FREEZE = FINETUNING / "dataset_freeze.json"

pytestmark = pytest.mark.skipif(
    not (FINETUNING / "ftbuild").is_dir(), reason="the finetuning kit is not in this checkout"
)

if str(FINETUNING) not in sys.path:
    sys.path.insert(0, str(FINETUNING))

from ftbuild.checks import _check_profile_headcount, written_counts
from ftbuild.profiles import states_total
from ftbuild.scenario import Profile, Scenario


def example(text: str, total: int, *sizes: int) -> SimpleNamespace:
    groups = [Profile(f"groupe-{i}", size) for i, size in enumerate(sizes, start=1)]
    return SimpleNamespace(text=text, scenario=Scenario(travellers=total, profiles=groups))


# --- the sentence templates -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("template", "stated"),
    [
        ("Nous sommes {n} avec {B} chacun, sauf {who} qui {have_only} {b}.", True),
        ("{k} d'entre nous : {b} par personne. Les {r} autres : {B} par personne.", True),
        ("Budget de {B} par personne pour tous, à l'exception de {who} ({b}).", False),
        ("Arriver au plus tard le {d0} (et le {d1} pour {k} d'entre nous).", False),
        ("Départ à partir du {d0} pour tous, mais {k} d'entre nous ne partent pas avant.", False),
    ],
)
def test_a_template_states_the_total_only_when_it_writes_it(template, stated):
    assert states_total(template) is stated


# --- the gate that re-reads the text ----------------------------------------------------------------


def test_the_size_of_one_group_is_not_a_head_count():
    text = "Voyage Tizi Ouzou > Constantine. À l'exception de l'un de nous (150 euros)."
    assert _check_profile_headcount(example(text, 4, 1, 3))  # the total 4 and the rest 3: unwritten


def test_a_written_total_is_enough():
    text = "Nous sommes 6. Budget de 700 EUR pour tous, sauf 2 d'entre nous (180 €)."
    assert _check_profile_headcount(example(text, 6, 2, 4)) == []


def test_the_size_of_every_group_is_enough_and_a_repeated_size_must_be_written_twice():
    both = "Retour au plus tard le 15 mars ; 3 d'entre nous le 10 et les 5 autres le 15."
    assert _check_profile_headcount(example(both, 8, 3, 5)) == []
    once = "Retour au plus tard le 15 mars ; pour deux d'entre nous, le 10 mars."
    assert _check_profile_headcount(example(once, 4, 2, 2))  # "deux" once, two groups of 2


def test_a_day_of_the_month_or_part_of_an_amount_is_not_a_head_count():
    # Missed by the first audit of 0.2.0, which took "6" (6 décembre) and "2" (2 030,00 €) for sizes.
    december = "À l'exception de 2 d'entre nous (120€). Ah et aller le 6 décembre. Aller simple."
    assert _check_profile_headcount(example(december, 8, 2, 6))
    amount = (
        "Nous avons 2 030,00 euros chacun. Pour deux d'entre nous, retour le 23 septembre 2028."
    )
    assert _check_profile_headcount(example(amount, 4, 2, 2))
    year = "Arriver au plus tard le 8 juillet 2028, mais 4 d'entre nous le 30 juin 2028."
    assert _check_profile_headcount(example(year, 8, 4, 4))


def test_an_example_without_profiles_is_not_concerned():
    assert _check_profile_headcount(SimpleNamespace(text="Lyon-Alger", scenario=Scenario())) == []


def test_written_counts_reads_digits_and_words_but_not_dates_amounts_or_durations():
    counts = written_counts(
        "Deux voyageurs, 3 adultes, le 5 mai 2028, 120 €, dans 21 jours, 12/05."
    )
    assert counts == Counter({2: 1, 3: 1})


# --- the frozen dataset ----------------------------------------------------------------------------


def frozen():
    return json.loads(FREEZE.read_text(encoding="utf-8")) if FREEZE.is_file() else None


needs_freeze = pytest.mark.skipif(
    not FREEZE.is_file(), reason="dataset not frozen in this checkout"
)


def dataset_dir(record) -> Path:
    return ROOT / "data" / "finetuning" / f"v{record['version']}"


@needs_freeze
def test_the_data_files_are_exactly_the_frozen_ones():
    record = frozen()
    folder = dataset_dir(record)
    if not folder.is_dir():
        pytest.skip(f"{folder} is not in this checkout")
    moved = [
        name
        for name, digest in record["files"].items()
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest
    ]
    assert moved == [], f"a frozen dataset must not change: {moved} (new version = new freeze)"


@needs_freeze
def test_the_kaggle_package_is_made_of_the_frozen_files():
    record = frozen()
    package = ROOT / "data" / "finetuning" / "kaggle_upload"
    package /= f"coalitiontravel-finetuning-v{record['version'].replace('.', '')}"
    if not package.is_dir():
        pytest.skip(f"{package} has not been built")
    for name in ("train.jsonl", "validation.jsonl", "train_no_policy.jsonl"):
        shipped = hashlib.sha256((package / name).read_bytes()).hexdigest()
        assert shipped == record["files"][name], name
    assert json.loads((package / "manifest.json").read_text())["version"] == record["version"]


@needs_freeze
def test_no_profile_example_of_the_frozen_dataset_invents_a_head_count():
    record = frozen()
    folder = dataset_dir(record)
    if not folder.is_dir():
        pytest.skip(f"{folder} is not in this checkout")
    for split in ("train", "validation", "test"):
        rows = [json.loads(line)["messages"] for line in (folder / f"{split}.jsonl").open()]
        for number, messages in enumerate(rows):
            label = json.loads(messages[2]["content"])
            if not label["profiles"] or label["travellers"] is None:
                continue
            text = re.search(r"<request>\s*(.*?)\s*</request>", messages[1]["content"], re.DOTALL)[
                1
            ]
            sizes = Counter(profile["traveller_count"] for profile in label["profiles"])
            written = written_counts(text)
            stated = written[label["travellers"]] or all(written[s] >= n for s, n in sizes.items())
            assert stated, f"{split}[{number}]: {text!r}"


def test_a_changed_generator_cannot_slip_past_a_freeze():
    spec = importlib.util.spec_from_file_location("build_dataset", FINETUNING / "build_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    record = {"version": module.VERSION, "files": {"train.jsonl": "aaa", "test.jsonl": "bbb"}}
    assert module.frozen_drift(None, {"train.jsonl": "x"}) == []  # nothing frozen
    assert module.frozen_drift({**record, "version": "0.0.1"}, {"train.jsonl": "x"}) == []
    assert module.frozen_drift(record, {"train.jsonl": "aaa", "test.jsonl": "bbb"}) == []
    assert module.frozen_drift(record, {"train.jsonl": "aaa", "test.jsonl": "ccc"}) == [
        "test.jsonl"
    ]
    assert module.frozen_drift(record, {"train.jsonl": "aaa"}) == ["test.jsonl"]  # a file vanished
    only_data = module.data_files({"a.jsonl": "1", "README.md": "2", "quality_report.json": "3"})
    assert only_data == {"a.jsonl": "1"}
