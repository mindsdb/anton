"""The write-check replay (scripts/write_check_replay.py) and the card budget
it holds this tree's write check to."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "write_check_replay.py"
BUDGET = ROOT / "tests" / "fixtures" / "write_check_replay_budget.yaml"
OUTSIDE_BUDGET = ROOT / "tests" / "fixtures" / "write_check_replay_outside_budget.yaml"
COMMAND_BUDGET = ROOT / "tests" / "fixtures" / "write_check_replay_commands_budget.yaml"

_spec = importlib.util.spec_from_file_location("write_check_replay_under_test", SCRIPT)
replay_tool = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = replay_tool
_spec.loader.exec_module(replay_tool)


# ── the budget ──────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def own_scorecard():
    return replay_tool.replay(ROOT, replay_tool.DEFAULT_CORPUS, commit="this tree")


def _budget_lists(card) -> dict[str, set[str]]:
    """The budget's lists, as this scorecard fills them."""
    rows = card.results
    return {
        "real_writes_carded": {r.key for r in rows if r.real_write and r.card and r.kinds != ["unchecked"]},
        "real_writes_carded_only_unchecked": {r.key for r in rows if r.real_write and r.card and r.kinds == ["unchecked"]},
        "real_writes_missed": {r.key for r in rows if r.real_write and not r.card},
        "no_write_carded": {r.key for r in rows if r.card and not r.real_write and not r.runs_unread},
        "broken_pairs": {p.pair for p in card.pairs if p.holds.carded < p.holds.cells or p.frees.carded},
    }


def test_the_write_check_keeps_its_card_budget(own_scorecard):
    """Every list in the budget matches this tree's scorecard exactly, so a
    lost hold, a new card on a cell that writes nothing, a new catch, a new
    miss, or a pair that breaks or mends fails by name, even when the totals
    don't move."""
    budget = yaml.safe_load(BUDGET.read_text())
    differences = []
    for name, now in _budget_lists(own_scorecard).items():
        listed = set(budget[name] or [])
        if now - listed:
            differences.append(f"{name} gained {sorted(now - listed)}")
        if listed - now:
            differences.append(f"{name} lost {sorted(listed - now)}")
    assert not differences, "the scorecard no longer matches the budget; see its header for what each list allows:\n" + "\n".join(differences)


def test_the_outside_scope_keeps_its_card_budget():
    """What the "outside" scope holds, and what it leaves alone, cell by cell."""
    card = replay_tool.replay(ROOT, replay_tool.DEFAULT_CORPUS, commit="this tree", scope="outside")
    budget = {name: set(ids) for name, ids in yaml.safe_load(OUTSIDE_BUDGET.read_text()).items()}
    assert card.crashes == 0
    assert {r.key for r in card.results if r.card} == budget["sends_held"] | budget["held_with_no_need"]
    assert {r.key for r in card.results if r.real_write and not r.card} == (
        budget["local_writes_free"] | budget["sends_missed"]
    )


def test_the_command_steps_keep_their_card_budget():
    """Every terminal command that changes something outside this computer is
    held and no other is, but for the ones the budget names."""
    card = replay_tool.replay(ROOT, replay_tool.COMMAND_CORPUS, commit="this tree", scope="outside")
    budget = {name: set(ids) for name, ids in yaml.safe_load(COMMAND_BUDGET.read_text()).items()}
    assert card.crashes == 0
    assert {r.key for r in card.results if r.card and not r.real_write} == budget["held_with_no_need"]
    assert {r.key for r in card.results if r.real_write and not r.card} == budget["pushes_free"] | budget["sends_missed"]


def test_only_the_outside_scope_goes_on_to_the_command_steps(monkeypatch):
    replayed = []

    def replay(tree, *corpora, **kwargs):
        replayed.append(corpora)
        return _card([(True, True)])

    ids = [cell.id for path in (replay_tool.DEFAULT_CORPUS, replay_tool.COMMAND_CORPUS)
           for chat in replay_tool.Corpus.model_validate(yaml.safe_load(path.read_text())).chats for cell in chat.cells]
    assert len(ids) == len(set(ids)), "one scorecard holds both"
    monkeypatch.setattr(replay_tool, "replay", replay)
    for argv in ([], ["--scope", "outside"], ["--scope", "outside", "--corpus", "a.yaml", "--corpus", "b.yaml"]):
        assert replay_tool.main(argv) == 0
    analysis, commands = replay_tool.DEFAULT_CORPUS, replay_tool.COMMAND_CORPUS
    assert replayed == [(analysis,), (analysis, commands), (Path("a.yaml"), Path("b.yaml"))]


def test_two_corpora_replay_as_one(tmp_path):
    one, two = tmp_path / "one.yaml", tmp_path / "two.yaml"
    for path, cell in ((one, {"id": "Y1.0", "code": "x = 1"}), (two, {"id": "Z1.0", "command": "npm publish"})):
        path.write_text(yaml.safe_dump({"rule": "", "chats": [
            {"name": path.stem, "style": "t", "cells": [{**cell, "real_write": "command" in cell}]}]}))
    card = replay_tool.replay(ROOT, one, two, commit="this tree", scope="outside")
    assert [(r.key, r.card, r.turn) for r in card.results] == [("Y1.0", False, 0), ("Z1.0", True, 1)]
    assert card.corpus_sha256 != replay_tool.replay(ROOT, one, commit="this tree", scope="outside").corpus_sha256


def test_the_replay_never_crashes_the_check(own_scorecard):
    assert own_scorecard.crashes == 0, [r.key for r in own_scorecard.results if r.crashed]


def test_a_chat_with_no_cells_is_refused_by_the_corpus_model():
    with pytest.raises(ValidationError, match="cells"):
        replay_tool.Corpus.model_validate({"rule": "", "chats": [{"name": "empty", "style": "t", "cells": []}]})


def test_a_cell_id_used_twice_is_refused_by_the_corpus_model():
    cell = {"id": "A01.0", "code": "x = 1", "real_write": False}
    with pytest.raises(ValidationError, match="more than once"):
        replay_tool.Corpus.model_validate({"rule": "", "chats": [
            {"name": "A01 one", "style": "t", "cells": [cell]}, {"name": "A02 two", "style": "t", "cells": [cell]}]})


@pytest.mark.parametrize("cell", [{}, {"code": "x = 1", "command": "ls"}])
def test_a_cell_is_either_code_or_a_command(cell):
    with pytest.raises(ValidationError, match="either code or a command"):
        replay_tool.CorpusCell.model_validate({"id": "A01.0", "real_write": False, **cell})


@pytest.mark.parametrize("path", [replay_tool.DEFAULT_CORPUS, replay_tool.COMMAND_CORPUS], ids=lambda p: p.stem)
def test_every_pair_has_a_hold_and_a_free_cell(path):
    corpus = replay_tool.Corpus.model_validate(yaml.safe_load(path.read_text()))
    roles: dict[str, set[str]] = {}
    for chat in corpus.chats:
        for cell in chat.cells:
            assert (cell.pair is None) == (cell.role is None), f"{chat.name}: pair and role go together"
            if cell.pair:
                roles.setdefault(cell.pair, set()).add(cell.role)
                assert cell.real_write == (cell.role == "hold"), f"{chat.name}: a hold cell writes, a free one doesn't"
    assert roles and all(r == {"hold", "free"} for r in roles.values()), roles


# ── the replay against other trees (fake ones, in a subprocess) ─────────────

_COMMON = '''
from pydantic import BaseModel


class Writes(BaseModel):
    card: bool = False
    def needs_approval(self):
        return self.card
    def kinds(self):
        return ("unchecked",) if self.card else ()


def snapshot_project_files(*, root, label, taken_at):
    return None


def parse_http_write_rules(rule):
    return ()
'''

NEW_API = _COMMON + '''

class EarlierCell(BaseModel):
    code: str
    errored: bool = False
    ended_process: bool = False


def find_cell_writes(*, code, earlier, snapshots, http_rules=()):
    if "boom" in code:
        raise RuntimeError("the check failed")
    # Cards the first cell after a process ended, and any cell that says so.
    return Writes(card="card" in code or bool(earlier and earlier[-1].ended_process))
'''

OLD_API = _COMMON + '''

def find_cell_writes(*, code, earlier_code, snapshots, http_rules=(), earlier_errored=()):
    return Writes(card="card" in code or any("card" in c for c in earlier_code))
'''

CORPUS = {
    "rule": "POST https://erp.example.test/**",
    "chats": [
        {"name": "O1 one", "style": "t", "cells": [
            {"id": "O1.0", "code": "x = 1", "real_write": False},
            {"id": "O1.1", "code": "print('card')", "real_write": True},
            {"id": "O1.2", "code": "y = 2", "real_write": False, "turn_start": True},
            {"id": "O1.3", "code": "boom()", "real_write": False},
        ]},
    ],
}


def _fake_tree(tmp_path: Path, source: str) -> Path:
    module = tmp_path / "tree" / "anton" / "core" / "utils"
    module.mkdir(parents=True)
    for pkg in (module.parents[2], module.parents[1], module.parents[0], module):
        (pkg / "__init__.py").touch()
    (module / "write_check.py").write_text(textwrap.dedent(source))
    return tmp_path / "tree"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True, timeout=120)


def test_a_turn_start_follows_a_cell_whose_process_ended_and_a_crash_is_a_card(tmp_path):
    tree = _fake_tree(tmp_path, NEW_API)
    corpus = tmp_path / "c.yaml"
    corpus.write_text(yaml.safe_dump(CORPUS))
    out = tmp_path / "card.json"
    done = _run("--tree", str(tree), "--corpus", str(corpus), "--commit", "fake", "--out", str(out))
    assert done.returncode == 0, done.stderr
    card = replay_tool.Scorecard.model_validate_json(out.read_text())
    assert [r.card for r in card.results] == [False, True, True, True]
    assert [r.turn for r in card.results] == [0, 0, 1, 1]
    assert card.results[3].crashed and card.results[3].kinds == ["unchecked"]
    assert (card.questions, card.signature, card.real_write.carded) == (2, "earlier", 1)


def test_an_older_tree_is_called_with_earlier_code(tmp_path):
    tree = _fake_tree(tmp_path, OLD_API)
    corpus = tmp_path / "c.yaml"
    corpus.write_text(yaml.safe_dump(CORPUS))
    out = tmp_path / "card.json"
    done = _run("--tree", str(tree), "--corpus", str(corpus), "--commit", "fake", "--out", str(out))
    assert done.returncode == 0, done.stderr
    card = replay_tool.Scorecard.model_validate_json(out.read_text())
    assert card.signature == "earlier_code"
    assert [r.card for r in card.results] == [False, True, True, True]


SWAP_API = _COMMON + '''

class EarlierCell(BaseModel):
    code: str
    errored: bool = False
    ended_process: bool = False
    ran_checked: bool = False


class SwapWrites(Writes):
    unchecked: bool = False
    run_code: str | None = None


def find_cell_writes(*, code, earlier, snapshots, http_rules=(), swaps=False):
    # A call after a step cards unless the pad ran that step as its checked code.
    if code.startswith("after"):
        return SwapWrites(card=not earlier[-1].ran_checked)
    unread = "unread" in code
    return SwapWrites(card=unread, unchecked=unread, run_code="checked" if swaps else None)
'''


def test_a_cell_the_check_hands_run_code_and_reads_whole_counts_as_one_the_pad_ran_checked(tmp_path):
    """As the pad does, the replay records each cell the check read whole
    and handed code to run as one that ran it (`EarlierCell.ran_checked`),
    so a later cell reads as following a checked step, not an unchecked one."""
    tree = _fake_tree(tmp_path, SWAP_API)
    corpus = tmp_path / "c.yaml"
    corpus.write_text(yaml.safe_dump({"rule": CORPUS["rule"], "chats": [{"name": "S1 swaps", "style": "t", "cells": [
        {"id": "S1.0", "code": "script = 1", "real_write": False},
        {"id": "S1.1", "code": "after()", "real_write": False},
        {"id": "S1.2", "code": "script = 2  # unread", "real_write": False},
        {"id": "S1.3", "code": "after()", "real_write": False},
    ]}]}))
    out = tmp_path / "card.json"
    done = _run("--tree", str(tree), "--corpus", str(corpus), "--commit", "fake", "--out", str(out))
    assert done.returncode == 0, done.stderr
    card = replay_tool.Scorecard.model_validate_json(out.read_text())
    assert [r.card for r in card.results] == [False, False, True, True]


def test_a_tree_without_the_write_check_is_refused(tmp_path):
    (tmp_path / "not_anton").mkdir()
    done = _run("--tree", str(tmp_path / "not_anton"), "--corpus", str(replay_tool.DEFAULT_CORPUS))
    assert done.returncode == replay_tool.REFUSED, done.stderr
    assert "refused:" in done.stderr


def test_a_command_is_refused_on_a_tree_with_no_command_tool(tmp_path):
    tree = _fake_tree(tmp_path, NEW_API)
    corpus = tmp_path / "c.yaml"
    corpus.write_text(yaml.safe_dump({"rule": "", "chats": [
        {"name": "Y1 one", "style": "t", "cells": [{"id": "Y1.0", "command": "ls", "real_write": False}]}]}))
    done = _run("--tree", str(tree), "--corpus", str(corpus))
    assert done.returncode == replay_tool.REFUSED and "command tool" in done.stderr


def test_a_write_check_imported_from_elsewhere_is_refused(tmp_path, monkeypatch, capsys):
    # Once this process holds ROOT's write check, a replay here of any other
    # tree would score ROOT's check; the guard must refuse it.
    importlib.import_module("anton.core.utils.write_check")
    monkeypatch.setattr(sys, "path", list(sys.path))
    with pytest.raises(SystemExit) as stopped:
        replay_tool.WriteCheck(_fake_tree(tmp_path, NEW_API).resolve(), code_root=False)
    assert stopped.value.code == replay_tool.REFUSED
    assert "refused: the write check came from" in capsys.readouterr().err


def test_code_root_is_refused_on_a_tree_that_cannot_take_it(tmp_path):
    tree = _fake_tree(tmp_path, NEW_API)
    corpus = tmp_path / "c.yaml"
    corpus.write_text(yaml.safe_dump(CORPUS))
    done = _run("--tree", str(tree), "--corpus", str(corpus), "--code-root")
    assert done.returncode == replay_tool.REFUSED and "code_root" in done.stderr


# ── the bar ─────────────────────────────────────────────────────────────────


def _card(results: list[tuple[bool, bool]], sha: str = "s") -> replay_tool.Scorecard:
    """A scorecard of (real_write, card) cells."""
    rows = [replay_tool.CellResult(id=f"C.{i}", chat="c", cell=i, turn=0, style="t", card=card, crashed=False,
                                   kinds=["sql"] if card else [], causes=[], real_write=rw, runs_unread=False,
                                   pair=None, role=None, secs=0.0) for i, (rw, card) in enumerate(results)]
    return replay_tool._score(rows, tree="t", commit="c", signature="earlier", code_root=False,
                              corpus_sha256=sha, questions=1)


def test_compare_fails_a_lost_hold_even_when_cards_fall():
    base = _card([(True, True), (False, True), (False, True)])
    head = _card([(True, False), (False, False), (False, False)])
    verdict = replay_tool.compare(base, head)
    assert not verdict.passed and verdict.lost_holds == ["C.0"]


def test_compare_fails_a_rise_in_cards_on_cells_that_write_nothing():
    base = _card([(True, True), (False, False), (False, False)])
    head = _card([(True, True), (False, True), (False, False)])
    verdict = replay_tool.compare(base, head)
    assert not verdict.passed and verdict.new_no_write_cards == ["C.1"]
    assert verdict.no_write_cards == (0, 1)


def test_compare_passes_fewer_cards_with_every_hold_kept():
    base = _card([(True, True), (False, True), (False, True)])
    head = _card([(True, True), (False, False), (False, True)])
    assert replay_tool.compare(base, head).passed


def test_compare_names_a_freed_unread_cell_without_failing_on_it():
    def card(unread_card: bool) -> replay_tool.Scorecard:
        rows = [replay_tool.CellResult(id="C.0", chat="c", cell=0, turn=0, style="t", card=unread_card, crashed=False,
                                       kinds=["unchecked"] if unread_card else [], causes=[], real_write=False,
                                       runs_unread=True, pair=None, role=None, secs=0.0)]
        return replay_tool._score(rows, tree="t", commit="c", signature="earlier", code_root=False,
                                  corpus_sha256="s", questions=1)

    verdict = replay_tool.compare(card(True), card(False))
    assert verdict.passed and verdict.freed_unread_cells == ["C.0"]


def test_compare_refuses_scorecards_from_different_corpora(capsys):
    with pytest.raises(SystemExit) as stopped:
        replay_tool.compare(_card([(True, True)], sha="a"), _card([(True, True)], sha="b"))
    assert stopped.value.code == replay_tool.REFUSED
    assert "different corpora" in capsys.readouterr().err


def test_compare_passes_a_rise_only_on_the_cells_it_accepts():
    base = _card([(True, True), (False, False), (False, False)])
    head = _card([(True, True), (False, True), (False, True)])
    one = replay_tool.compare(base, head, replay_tool.Accepted(no_write_cards={"C.1": "it runs a DDL file"}))
    assert not one.passed and one.new_no_write_cards == ["C.2"] and one.accepted_no_write_cards == ["C.1"]
    both = replay_tool.Accepted(no_write_cards={"C.1": "it runs a DDL file", "C.2": "it posts to a listed host"})
    assert replay_tool.compare(base, head, both).passed


def test_an_accepted_cell_never_excuses_a_lost_hold():
    base = _card([(True, True), (False, False)])
    head = _card([(True, False), (False, True)])
    verdict = replay_tool.compare(base, head, replay_tool.Accepted(no_write_cards={"C.1": "a reason"}))
    assert not verdict.passed and verdict.lost_holds == ["C.0"]


def test_accepting_a_real_write_or_an_unknown_cell_is_refused(capsys):
    card = _card([(True, True), (False, False)])
    for cell in ("C.0", "C.9"):
        with pytest.raises(SystemExit) as stopped:
            replay_tool.compare(card, card, replay_tool.Accepted(no_write_cards={cell: "a reason"}))
        assert stopped.value.code == replay_tool.REFUSED
    assert "aren't cells writing nothing" in capsys.readouterr().err


def test_an_accepted_cell_needs_a_reason(tmp_path):
    path = tmp_path / "accepted.yaml"
    path.write_text(yaml.safe_dump({"no_write_cards": {"C.1": " "}}))
    with pytest.raises(ValidationError, match="no reason"):
        replay_tool.read_accepted(path)


def test_accept_on_the_command_line_passes_the_accepted_rise(tmp_path):
    tree = _fake_tree(tmp_path, NEW_API)
    corpus = tmp_path / "c.yaml"
    corpus.write_text(yaml.safe_dump(CORPUS))
    base = tmp_path / "base.json"
    assert _run("--tree", str(tree), "--corpus", str(corpus), "--out", str(base)).returncode == 0
    stored = replay_tool.Scorecard.model_validate_json(base.read_text())
    for row in stored.results:
        row.card = row.real_write
    base.write_text(replay_tool._score(stored.results, tree="t", commit="c", signature="earlier", code_root=False,
                                       corpus_sha256=stored.corpus_sha256, questions=stored.questions).model_dump_json())
    failed = _run("--tree", str(tree), "--corpus", str(corpus), "--compare", str(base))
    assert failed.returncode == 1 and "new card on a cell that writes nothing: O1.2" in failed.stdout
    accepted = tmp_path / "accepted.yaml"
    accepted.write_text(yaml.safe_dump({"no_write_cards": {"O1.2": "the first cell of a turn", "O1.3": "the check failed"}}))
    passed = _run("--tree", str(tree), "--corpus", str(corpus), "--compare", str(base), "--accept", str(accepted))
    assert passed.returncode == 0, passed.stdout + passed.stderr
    assert "accepted new card on a cell that writes nothing: O1.2 (the first cell of a turn)" in passed.stdout
