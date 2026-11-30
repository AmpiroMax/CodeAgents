import json

from codeagents.core.conversation.file_mentions import file_mention_note
from codeagents.core.workspace import Workspace
from codeagents.tools.filesystem import edit_file


def test_explicit_excerpt_targets_normal_guarded_edit(tmp_path):
    (tmp_path / "a.py").write_text("first\nsecond\nlast\n")
    ws = Workspace.from_path(tmp_path)
    note = file_mention_note(ws, "Check @a.py:2-2 then @a.py:2-2")
    [excerpt] = json.loads(note.split("\n", 1)[1])
    assert excerpt["lines"] == "2|second"
    result = edit_file(ws, {"path": "a.py", "selection_id": excerpt["selection_id"], "new_text": "changed"})
    assert result["status"] == "edited"
    assert (tmp_path / "a.py").read_text() == "first\nchanged\nlast\n"


def test_mentions_respect_explicit_ranges_workspace_and_size(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (tmp_path / "private.txt").write_text("secret")
    (root / "alias").symlink_to(tmp_path / "private.txt")
    (root / "code.txt").write_text("large" * 8000)
    ws = Workspace.from_path(root)
    assert not file_mention_note(ws, "code.txt @code.txt:1-999 @alias:1-2 @../private.txt:1-1")
    assert not file_mention_note(ws, "@code.txt:1-1")
