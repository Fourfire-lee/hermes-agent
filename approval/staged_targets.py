"""What a held skill write was written against, so approval can tell when that has changed since.

A write waits in the pending store while the user, the chat's own agent or another approval may change
the same skill. Replaying it then would silently undo the newer change."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from approval import write_approval as wa
from utils import atomic_json_write

logger = logging.getLogger(__name__)


def _ops(payload: dict[str, Any]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """``(skill, file, op)`` per staged operation; a delete's file is ``""``, the whole folder. A create is
    left out: it already refuses a skill that exists."""
    for op in payload.get("operations") or [payload]:
        action = op["action"]
        if action == "create":
            continue
        rewrite = action == "edit" or (action == "patch" and op.get("content"))
        yield op["name"], "" if action == "delete" else (not rewrite and op.get("file_path")) or "SKILL.md", op


def _locate(name: str, label: str) -> Optional[Path]:
    """The file or folder an op changes; None for a missing skill or a path the write would refuse."""
    folder = wa._find_skill_path(name)
    if folder is None or not label:
        return folder
    return wa._skill_manager()._resolve_supporting_file(folder, label, writing=False)[0]


def _digest(name: str, label: str) -> Optional[str]:
    """Content hash of an op's target, or None when it is absent or unreadable."""
    path = _locate(name, label)
    try:
        if path is None or not path.is_dir():
            return hashlib.sha256(path.read_bytes()).hexdigest() if path else None
        whole = hashlib.sha256()
        for file in sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            whole.update(f"{file.relative_to(path).as_posix()}\0{hashlib.sha256(file.read_bytes()).hexdigest()}\n".encode())
        return whole.hexdigest()
    except OSError:
        return None


def snapshot(payload: dict[str, Any]) -> list[list[Optional[str]]]:
    """``[skill, file, digest]`` per target, stored with the staged write."""
    return [[name, label, _digest(name, label)]
            for name, label in dict.fromkeys((name, label) for name, label, _ in _ops(payload))]


def _still_exact(payload: dict[str, Any], name: str, label: str) -> bool:
    """Whether every change to this file is a targeted patch whose text is still there word for word, once:
    then only other lines of the file changed, and the patch keeps them."""
    path = _locate(name, label)
    if not label or path is None or not path.is_file():
        return False
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    return all(op["action"] == "patch" and not op.get("content") and text.count(op["old_string"]) == 1
               for op_name, op_label, op in _ops(payload) if (op_name, op_label) == (name, label))


def replay(record: dict[str, Any], apply: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run ``apply`` for an approved record unless one of its targets changed since it was staged. The check
    and the write share the skills' mutation locks. A record staged before targets were stored is not checked."""
    names = {name for op in record["payload"].get("operations") or [record["payload"]] if (name := op.get("name"))}
    with wa._skill_manager()._skill_mutation_locks(names):
        # Read again: an approval just before this one may have moved its targets on (below).
        payload = (wa.get_pending(wa.SKILLS, record["id"]) or record)["payload"]
        for name, label, digest in payload.get("targets", ()):
            if _digest(name, label) != digest and not _still_exact(payload, name, label):
                return {"success": False, "error": (
                    f"{label or 'the skill folder'} of '{name}' changed after this write was staged, and applying it "
                    f"could undo that change. Compare with /skills diff {record['id']}, then reject it and ask for the "
                    "change again.")}
        # Writes held later were made knowing this one was on its way: approving it is no conflict for them.
        later = [(rec, target, wa._find_skill_path(target[0])) for rec in wa.list_pending(wa.SKILLS)
                 if rec["id"] != record["id"] and rec["created_at"] >= record["created_at"]
                 for target in rec["payload"].get("targets", ()) if _digest(*target[:2]) == target[2]]
        before = {wa._find_skill_path(name) for name in names} - {None}
        result = apply()
        if result.get("success"):
            # By folder, since one skill has several names. Only the skills this approval locked and wrote.
            after = {wa._find_skill_path(name) for name in names} - {None}
            for rec, target, folder in later:
                if folder in before or wa._find_skill_path(target[0]) in after:
                    target[2] = _digest(*target[:2])
                    _store(rec)
        return result


def _store(record: dict[str, Any]) -> None:
    try:
        if wa.get_pending(wa.SKILLS, record["id"]):  # not one rejected meanwhile
            atomic_json_write(wa._pending_path(wa.SKILLS, record["id"]), record)
    except OSError:  # the approved write is saved; the later one is then refused as changed
        logger.warning("Could not update pending skill write %s", record["id"], exc_info=True)
