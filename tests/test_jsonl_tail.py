import json

import pytest

from codeagents.observability.request_log import ServiceRequestLogger


def test_tail_returns_whole_records_across_read_boundaries(tmp_path):
    log = ServiceRequestLogger(tmp_path / "log.jsonl")
    assert log.tail() == []
    rows = [{"text": "я" * 70000}, {"text": "line\u2028separator"}, {"text": "last"}]
    raw = [json.dumps(row, ensure_ascii=False).encode() for row in rows]
    log.path.write_bytes(b"\r\n".join(raw))
    for n in (1, 2, 3, 50, 0, -1):
        assert log.tail(n) == rows[-n:]


def test_tail_only_requires_selected_json_lines_to_parse(tmp_path):
    log = ServiceRequestLogger(tmp_path / "log.jsonl")
    log.path.write_bytes(b'broken\n{"ok":true}\n')
    assert log.tail(1) == [{"ok": True}]
    with pytest.raises(json.JSONDecodeError):
        log.tail(2)
