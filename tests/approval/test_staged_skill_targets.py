"""A held skill write is approved only onto the content it was written against."""

import json
from pathlib import Path

import pytest

from agent.delegation_context import delegated_child_context
from approval import write_approval as wa
from hermes_cli import write_approval_commands as commands
from tools.skill_manager_tool import skill_manage

HEAD = "---\nname: demo\ndescription: Use when probing. Probe.\n---\n# Demo\n"
BODY = HEAD + "\nWait 120 seconds for the server to start.\nKeep the log.\n"


@pytest.fixture
def skill(tmp_path, monkeypatch):
    """An installed skill with one supporting file; ``skills.write_approval`` stays at its default, off."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    folder = home / "skills" / "demo"
    (folder / "references").mkdir(parents=True)
    (folder / "SKILL.md").write_text(BODY, encoding="utf-8")
    (folder / "references" / "notes.md").write_text("first notes\n", encoding="utf-8")
    return folder


def _by_subagent(*ops, flat=False):
    with delegated_child_context("child-session"):
        return json.loads(skill_manage(**ops[0]) if flat else skill_manage(action="", name="", operations=list(ops)))


def _review(*args):
    return commands.handle_pending_subcommand("skills", list(args))


def _files(folder: Path):
    return {p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8") for p in folder.rglob("*") if p.is_file()}


WRITES = {
    "rewrite": {"action": "patch", "content": HEAD + "\nRewritten.\n"},
    "write_file": {"action": "write_file", "file_path": "references/notes.md", "file_content": "from the subagent\n"},
    "remove_file": {"action": "remove_file", "file_path": "references/notes.md"},
    "delete": {"action": "delete"},
    "patch": {"action": "patch", "old_string": "Wait 120 seconds for the server to start.",
              "new_string": "Wait 90 seconds for the server to start."},
    "replace_all": {"action": "patch", "old_string": "Keep", "new_string": "Drop", "replace_all": True},
}


@pytest.mark.parametrize("flat", [False, True], ids=["batch", "flat"])
@pytest.mark.parametrize("write", WRITES)
def test_approval_refuses_a_target_that_changed_and_applies_one_that_did_not(skill, write, flat):
    op = {"name": "demo", **WRITES[write]}
    stale = _by_subagent(op, flat=flat)["pending_id"]
    # The user or the chat's own agent changes the same files while the write waits.
    (skill / "SKILL.md").write_text(BODY.replace("120", "180") + "Keep this too.\n", encoding="utf-8")
    (skill / "references" / "notes.md").write_text("newer notes\n", encoding="utf-8")
    newer = _files(skill)

    out = _review("approve", stale)

    assert out.startswith("Approved 0 ") and "changed after this write was staged" in out, out
    assert _files(skill) == newer
    assert wa.get_pending("skills", stale), "a refused write stays pending"

    fresh = _by_subagent({**op, **({"old_string": "Wait 180 seconds for the server to start."} if write == "patch" else {})},
                         flat=flat)["pending_id"]
    assert _review("approve", fresh).startswith("Approved 1 ")
    assert not skill.exists() if write == "delete" else _files(skill) != newer


def test_a_targeted_patch_still_applies_when_only_other_lines_changed(skill):
    held = _by_subagent({"name": "demo", **WRITES["patch"]})["pending_id"]
    (skill / "SKILL.md").write_text(BODY + "A newer lesson.\n", encoding="utf-8")
    assert _review("approve", held).startswith("Approved 1 ")
    assert (skill / "SKILL.md").read_text(encoding="utf-8") == BODY.replace("120", "90") + "A newer lesson.\n"


def test_a_folder_delete_ignores_bytecode_a_script_run_left_behind(skill):
    held = _by_subagent({"name": "demo", "action": "delete"})["pending_id"]
    (skill / "scripts" / "__pycache__").mkdir(parents=True)
    (skill / "scripts" / "__pycache__" / "x.pyc").write_bytes(b"\0")
    assert _review("approve", held).startswith("Approved 1 ")
    assert not skill.exists()


def test_writes_held_one_after_the_other_are_approved_in_that_order(skill):
    new = {"name": "fresh"}
    held = [_by_subagent(op)["pending_id"] for op in (
        {**new, "action": "create", "content": HEAD.replace("demo", "fresh") + "\nOne.\n"},
        {**new, "action": "write_file", "file_path": "references/a.md", "file_content": "a\n"},
        {**new, "action": "patch", "old_string": "One.", "new_string": "Two."},
        {**new, "action": "patch", "content": HEAD.replace("demo", "fresh") + "\nThree.\n"},
        {**new, "action": "write_file", "file_path": "references/a.md", "file_content": "b\n"})]
    assert _review("approve", "all").startswith(f"Approved {len(held)} ")
    saved = _files(skill.parent / "fresh")
    assert saved["SKILL.md"].endswith("Three.\n") and saved["references/a.md"] == "b\n"


def test_an_older_held_write_does_not_replace_a_newer_approved_one(skill):
    op = {"name": "demo", "action": "write_file", "file_path": "references/notes.md"}
    older, newer = (_by_subagent({**op, "file_content": text})["pending_id"] for text in ("older\n", "newer\n"))
    assert _review("approve", newer).startswith("Approved 1 ")
    assert _review("approve", older).startswith("Approved 0 ")
    assert _files(skill)["references/notes.md"] == "newer\n"


def test_an_outside_edit_between_two_approvals_still_stops_the_second(skill):
    op = {"name": "demo", "action": "write_file", "file_path": "references/notes.md"}
    first, second = (_by_subagent({**op, "file_content": text})["pending_id"] for text in ("one\n", "two\n"))
    assert _review("approve", first).startswith("Approved 1 ")
    (skill / "references" / "notes.md").write_text("by hand\n", encoding="utf-8")
    assert _review("approve", second).startswith("Approved 0 ")
    assert _files(skill)["references/notes.md"] == "by hand\n"


def test_a_write_held_by_an_older_version_can_still_be_approved(skill):
    record = wa.stage_write("skills", {"name": "demo", **WRITES["write_file"]}, summary="s", origin="foreground")
    (skill / "references" / "notes.md").write_text("newer notes\n", encoding="utf-8")
    assert _review("approve", record["id"]).startswith("Approved 1 ")
    assert _files(skill)["references/notes.md"] == "from the subagent\n"
