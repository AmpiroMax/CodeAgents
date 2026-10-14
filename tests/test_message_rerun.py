"""Correcting a voice message's transcript and running a message again.

``PATCH /chats/{id}/messages/{index}`` and
``POST /chats/{id}/messages/{index}/rerun`` (docs/api-sessions-v2.md), plus
``meta.last_run`` — how the latest run ended — that the GUI's stop banner
and speed line read after a reload.
"""

from __future__ import annotations

import http.client
import io
import json
import math
import sqlite3
import threading
import wave
from array import array
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from codeagents.core.audio import AudioCaps, audio_ref_part, materialize_audio
from codeagents.core.chat_attachments import (
    audio_content_from_attachment,
    chat_attachments_dir,
    load_attachment,
    store_audio_bytes,
)
from codeagents.core.schemas import AssistantMessage, AudioContent, Chat, TextContent, UserMessage
from codeagents.core.stream_events import (
    StreamContextUsageEvent,
    StreamDeltaEvent,
    StreamDoneEvent,
    StreamModelInfoEvent,
)
from codeagents.core.workspace import Workspace
from codeagents.observability.request_log import ServiceRequestLogger
from codeagents.rag.chat_embeddings import ChatEmbeddingStore
from codeagents.stores.chat import ChatStore
from codeagents.stores.projects import ProjectStore
from codeagents.surfaces.http.runs import AgentPool, EventBus, RunManager
from codeagents.surfaces.http.server import AgentRequestHandler, ReusableThreadingHTTPServer

from sessions_fakes import FakeFactory, Gate, say, wait_for

HEARD = "найди погоду в масве"
MEANT = "найди погоду в Москве"


def wav_bytes(seconds: float = 1.0) -> bytes:
    samples = array("h", (int(8000 * math.sin(2 * math.pi * 400 * i / 16_000))
                          for i in range(int(seconds * 16_000))))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(samples.tobytes())
    return buffer.getvalue()


class Harness:
    def __init__(self, tmp_path: Path, factory: FakeFactory) -> None:
        self.ws = tmp_path / "pinned"
        self.ws.mkdir()
        self.factory = factory
        self.store = ChatStore(root=tmp_path / "chats")

        class H(AgentRequestHandler):
            pass

        H.agent = SimpleNamespace(workspace=Workspace.from_path(self.ws))  # type: ignore[assignment]
        H.chat_store = self.store
        H.project_store = ProjectStore(tmp_path / "projects.json")
        H.request_logger = ServiceRequestLogger(tmp_path / "requests.jsonl")
        H.allowed_cors_origins = frozenset()
        H.run_manager = RunManager(
            chat_store=self.store,
            default_workspace=self.ws,
            projects=H.project_store,
            agent_pool=AgentPool(factory=factory),
            bus=EventBus(),
            indexer=None,
            flush_interval=0.05,
        )
        self.runs = H.run_manager
        self.server = ReusableThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.host, self.port = self.server.server_address[:2]

    def request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, (json.loads(raw) if raw else {})

    def events(self, chat_id: str) -> list[dict]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        conn.request("GET", f"/chats/{chat_id}/events?after=0")
        resp = conn.getresponse()
        rows = [json.loads(line) for line in resp.read().decode().splitlines() if line.strip()]
        conn.close()
        return rows

    def voice_chat(self, *, later: bool = True) -> tuple[Chat, dict[str, Any]]:
        """A chat whose first user message is a transcribed recording."""
        chat = self.store.create(title="voice", meta={"mode": "agent"})
        meta = store_audio_bytes(
            chat_attachments_dir(self.store.root, chat.id), wav_bytes(), filename="v.wav"
        )
        meta["transcript"] = HEARD
        audio = audio_content_from_attachment(meta)
        messages: list[Any] = [UserMessage(index=0, content=[audio])]
        if later:
            messages += [
                AssistantMessage(index=1, content=[TextContent(text="В масве? Не знаю такого.")]),
                UserMessage(index=2, content=[TextContent(text="ну и ладно")]),
                AssistantMessage(index=3, content=[TextContent(text="Ок.")]),
            ]
        chat = Chat(id=chat.id, messages=messages, meta=chat.meta)
        self.store.save(chat)
        return chat, meta

    def close(self) -> None:
        self.runs.shutdown(timeout=2)
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def harness(tmp_path: Path):
    h = Harness(tmp_path, FakeFactory(say("Погода в Москве: +12")))
    yield h
    h.close()


# ── PATCH /chats/{id}/messages/{index} ──────────────────────────────────


def test_transcript_fix_keeps_the_recording(harness: Harness) -> None:
    h = harness
    chat, meta = h.voice_chat()
    status, body = h.request("PATCH", f"/chats/{chat.id}/messages/0", {"transcript": f"  {MEANT} "})
    assert status == 200, body
    [audio] = body["message"]["content"]
    assert audio["type"] == "audio" and audio["audio"] == MEANT
    assert audio["attachment_id"] == meta["attachment_id"] and audio["path"] == meta["path"]
    assert audio["meta"] == {"transcript_edited": True, "transcript_original": HEARD}

    stored = h.store.load(chat.id)
    assert len(stored.messages) == 4  # nothing else changes
    content = stored.messages[0].content[0]
    assert isinstance(content, AudioContent) and content.audio == MEANT
    # The attachment's own copy follows (re-attaching it reuses the fix).
    saved = load_attachment(chat_attachments_dir(h.store.root, chat.id), meta["attachment_id"])
    assert saved["transcript"] == MEANT and saved["transcript_engine"] == {"engine": "user"}

    # A second fix keeps the speech-to-text original.
    status, body = h.request("PATCH", f"/chats/{chat.id}/messages/0", {"transcript": "ещё раз"})
    assert status == 200
    assert body["message"]["content"][0]["meta"]["transcript_original"] == HEARD


def test_transcript_fix_errors(harness: Harness) -> None:
    h = harness
    chat, meta = h.voice_chat()
    path = f"/chats/{chat.id}/messages"
    assert h.request("PATCH", f"{path}/9", {"transcript": "x"}) == (404, {"error": "message_not_found"})
    status, body = h.request("PATCH", f"{path}/1", {"transcript": "x"})
    assert status == 400 and "not a user message" in body["error"]
    status, body = h.request("PATCH", f"{path}/2", {"transcript": "x"})
    assert status == 400 and "no voice recording" in body["error"]
    status, body = h.request("PATCH", f"{path}/0", {"transcript": "x", "attachment_id": "a_000000000000"})
    assert status == 400 and "no recording a_000000000000" in body["error"]
    assert h.request("PATCH", f"{path}/0", {"transcript": "  "})[0] == 400
    assert h.request("PATCH", f"{path}/0", {})[0] == 400
    assert h.request("PATCH", f"{path}/zero", {"transcript": "x"})[0] == 400
    assert h.request("PATCH", "/chats/nope/messages/0", {"transcript": "x"}) == (
        404,
        {"error": "chat_not_found"},
    )
    # The right recording by id works.
    body = {"transcript": MEANT, "attachment_id": meta["attachment_id"]}
    assert h.request("PATCH", f"{path}/0", body)[0] == 200


def test_transcript_fix_waits_for_the_run(tmp_path: Path) -> None:
    gate = Gate()
    h = Harness(tmp_path, FakeFactory(gate.script))
    try:
        chat, _meta = h.voice_chat(later=False)
        assert h.request("POST", f"/chats/{chat.id}/messages", {"text": "go"})[0] == 202
        assert gate.reached.wait(5)
        assert h.request("PATCH", f"/chats/{chat.id}/messages/0", {"transcript": MEANT}) == (
            409,
            {"error": "busy"},
        )
        assert h.request("POST", f"/chats/{chat.id}/messages/0/rerun", {}) == (409, {"error": "busy"})
        gate.release.set()
        wait_for(lambda: not h.runs.is_active(chat.id))
        assert h.request("PATCH", f"/chats/{chat.id}/messages/0", {"transcript": MEANT})[0] == 200
    finally:
        gate.release.set()
        h.close()


# ── POST /chats/{id}/messages/{index}/rerun ─────────────────────────────


def test_rerun_cuts_after_the_message_and_runs_it_again(harness: Harness) -> None:
    h = harness
    chat, meta = h.voice_chat()
    assert h.request("PATCH", f"/chats/{chat.id}/messages/0", {"transcript": MEANT})[0] == 200
    status, body = h.request(
        "POST", f"/chats/{chat.id}/messages/0/rerun", {"model": "qwen3:8b", "mode": "ask"}
    )
    assert status == 202, body
    assert body["chat_id"] == chat.id and body["run_id"].startswith("r_")
    events = h.events(chat.id)
    start = events[0]
    assert start["type"] == "run_start" and start["user_text"] == ""
    assert start["mode"] == "ask" and start["model"] == "qwen3:8b"
    [attachment] = start["attachments"]
    assert attachment["attachment_id"] == meta["attachment_id"]
    assert attachment["transcript"] == MEANT
    assert events[-1]["type"] == "run_end" and events[-1]["status"] == "completed"

    # The agent saw only the corrected voice message…
    sent, task = h.factory.agents[0].calls[0]
    assert task == "qwen3:8b" and len(sent.messages) == 1
    assert sent.messages[0].content[0].audio == MEANT
    # …and the stored chat is that message plus the new reply.
    stored = h.store.load(chat.id)
    assert [m.role for m in stored.messages] == ["user", "assistant"]
    assert stored.messages[1].content[0].text == "Погода в Москве: +12"
    assert stored.meta["mode"] == "ask"
    assert stored.meta["last_run"]["stop_reason"] == "completed"


def test_rerun_of_a_text_message(harness: Harness) -> None:
    h = harness
    chat, _meta = h.voice_chat()
    assert h.request("POST", f"/chats/{chat.id}/messages/2/rerun", {})[0] == 202
    assert h.events(chat.id)[0]["user_text"] == "ну и ладно"
    stored = h.store.load(chat.id)
    assert [m.index for m in stored.messages] == [0, 1, 2, 3]
    assert stored.messages[3].content[0].text == "Погода в Москве: +12"


def test_rerun_errors(harness: Harness) -> None:
    h = harness
    chat, _meta = h.voice_chat()
    path = f"/chats/{chat.id}/messages"
    assert h.request("POST", f"{path}/7/rerun", {}) == (404, {"error": "message_not_found"})
    status, body = h.request("POST", f"{path}/1/rerun", {})
    assert status == 400 and "not a user message" in body["error"]
    assert h.request("POST", f"{path}/-1/rerun", {})[0] == 400
    assert h.request("POST", f"{path}/0/rerun", {"mode": "nonsense"})[0] == 400
    assert h.request("POST", "/chats/nope/messages/0/rerun", {})[0] == 404
    # Nothing was cut by the refused requests.
    assert len(h.store.load(chat.id).messages) == 4
    assert not h.runs.is_active(chat.id)


def test_rerun_forgets_recall_chunks_of_the_dropped_messages(harness: Harness) -> None:
    class Embedder:
        def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
            return [[1.0, float(len(t))] for t in texts]

    h = harness
    chat, _meta = h.voice_chat()
    store = ChatEmbeddingStore(h.store.root / chat.id)
    for index, role, text in [(1, "assistant", "В масве"), (2, "user", "ну и ладно"), (3, "assistant", "Ок")]:
        store.index_message(
            message_index=index, role=role, text=text, embedding_client=Embedder(), embedding_model="e"
        )
    assert h.request("POST", f"/chats/{chat.id}/messages/0/rerun", {})[0] == 202
    wait_for(lambda: not h.runs.is_active(chat.id))
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("select count(*) from chunks").fetchone() == (0,)
        assert conn.execute("select count(*) from embeddings").fetchone() == (0,)


def test_forget_from_keeps_earlier_messages(tmp_path: Path) -> None:
    class Embedder:
        def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
            return [[1.0, 0.5] for _ in texts]

    store = ChatEmbeddingStore(tmp_path / "chat")
    for index in range(4):
        store.index_message(
            message_index=index, role="user", text=f"m{index}", embedding_client=Embedder(), embedding_model="e"
        )
    assert store.forget_from(2) == 2
    with sqlite3.connect(store.db_path) as conn:
        assert [r[0] for r in conn.execute("select message_index from chunks order by 1")] == [0, 1]
        assert conn.execute("select count(*) from embeddings").fetchone() == (2,)
    assert ChatEmbeddingStore(tmp_path / "empty").forget_from(0) == 0


# ── meta.last_run ───────────────────────────────────────────────────────


def test_last_run_records_how_the_run_ended(tmp_path: Path) -> None:
    def stalled(agent: Any, chat: Chat, task: str) -> Iterator[Any]:
        yield StreamModelInfoEvent(model="qwen3:32b")
        yield StreamDeltaEvent(content="Сейчас…")
        yield StreamContextUsageEvent(
            prompt_tokens=9000,
            completion_tokens=40,
            total_tokens=9040,
            context_window=32768,
            tokens_per_second=3.5,
        )
        yield StreamDoneEvent(model="qwen3:32b", stop_reason="stalled")

    factory = FakeFactory(stalled)
    h = Harness(tmp_path, factory)
    try:
        chat = h.store.create(title="t")
        assert h.request("POST", f"/chats/{chat.id}/messages", {"text": "go"})[0] == 202
        wait_for(lambda: not h.runs.is_active(chat.id))
        last = h.store.load(chat.id).meta["last_run"]
        assert last["status"] == "error" and last["stop_reason"] == "stalled"
        assert last["model"] == "qwen3:32b" and last["run_id"].startswith("r_")
        assert last["usage"] == {
            "prompt_tokens": 9000,
            "completion_tokens": 40,
            "total_tokens": 9040,
            "context_window": 32768,
            "tokens_per_second": 3.5,
        }
        assert last["ended_at"].endswith("Z")

        factory.script = say("ok")
        assert h.request("POST", f"/chats/{chat.id}/messages", {"text": "again"})[0] == 202
        wait_for(lambda: not h.runs.is_active(chat.id))
        last = h.store.load(chat.id).meta["last_run"]
        assert last["status"] == "completed" and last["stop_reason"] == "completed"
        assert "usage" not in last
    finally:
        h.close()


# ── what the model gets ─────────────────────────────────────────────────


def test_corrected_transcript_reaches_models_that_listen(tmp_path: Path) -> None:
    clip = tmp_path / "v.wav"
    clip.write_bytes(wav_bytes())
    fixed = [{"role": "user", "content": [
        audio_ref_part(path=str(clip), name="v.wav", duration_s=1.0, transcript=MEANT, transcript_edited=True)
    ]}]
    out, report = materialize_audio(fixed, AudioCaps(True, 30.0, "runtime"))
    parts = out[0]["content"]
    assert parts[0]["type"] == "input_audio" and report.clips == 1
    assert parts[-1] == {
        "type": "text",
        "text": f"[the user corrected the transcript of this voice message:]\n{MEANT}",
    }
    out, _ = materialize_audio(fixed, AudioCaps(False, source="runtime"))
    assert out[0]["content"] == f"[voice message: v.wav, 1.0 s; transcript corrected by the user]\n{MEANT}"

    # An uncorrected transcript is still only heard by a listening model.
    plain = [{"role": "user", "content": [
        audio_ref_part(path=str(clip), name="v.wav", duration_s=1.0, transcript=HEARD)
    ]}]
    out, _ = materialize_audio(plain, AudioCaps(True, 30.0, "runtime"))
    assert [p["type"] for p in out[0]["content"]] == ["input_audio"]


def test_user_message_marks_corrected_transcripts(tmp_path: Path) -> None:
    edited = AudioContent(
        path="a.wav", attachment_id="a_1", audio=MEANT, meta={"transcript_edited": True}
    )
    plain = AudioContent(path="b.wav", attachment_id="a_2", audio=HEARD)
    message = UserMessage(index=0, content=[edited, plain])
    refs = [part["x_audio_ref"] for part in message.to_openai(resolve_audio=lambda c: c.path)["content"]]
    assert refs[0]["transcript_edited"] is True and refs[0]["transcript"] == MEANT
    assert "transcript_edited" not in refs[1]
