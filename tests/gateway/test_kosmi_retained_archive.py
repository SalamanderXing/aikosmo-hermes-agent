"""Kosmi (AI Kosmo fork): a Cloud chat its owner deleted is archived, not erased.

The backend archives it through ``PATCH /api/sessions/{id} {"archived": true}``. The transcript stays in
state.db, and every recall surface another conversation can reach treats the chat as absent: session_search
discovery (FTS and title match), read, scroll, and gateway ``/resume``. None of Hermes' own passes (idle
auto-archive, recoverable unarchive, reopen on a new message) brings it back. The idle sweep's archive stays
searchable as upstream.
"""

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from session_retention import run_auto_archive
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search

DELETED = "kosmi_deleted_chat"
OTHER = "kosmi_other_users_chat"
NEEDLE = "zanzibarquokka"


@pytest.fixture
def db(tmp_path, api_store):
    handle = open_persistence(profile_scope(home=tmp_path))
    api_store(handle)
    try:
        yield handle
    finally:
        handle.close()


@pytest.fixture
def adapter(db):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._home_stores[str(get_hermes_home())] = db
    return adapter


def _app(adapter):
    app = web.Application()
    app.router.add_patch("/api/sessions/{session_id}", adapter._handle_patch_session)
    app.router.add_get("/api/sessions", adapter._handle_list_sessions)
    app.router.add_get("/api/sessions/{session_id}/messages", adapter._handle_session_messages)
    app.router.add_delete("/api/sessions/{session_id}", adapter._handle_delete_session)
    return app


def _seed(db):
    seed_session(db, DELETED, "api_server", title=f"Plan {NEEDLE}")
    ids = seed_messages(
        db, DELETED,
        {"role": "user", "content": f"My private {NEEDLE} notes"},
        {"role": "assistant", "content": f"Noted the {NEEDLE} plan."},
    )
    seed_session(db, OTHER, "api_server")
    seed_messages(db, OTHER, {"role": "user", "content": "hello"})
    return ids


async def _archive(adapter, session_id=DELETED):
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await cli.patch(f"/api/sessions/{session_id}", json={"archived": True})
        assert resp.status == 200, await resp.text()
        listed = await (await cli.get("/api/sessions")).json()
        messages = await (await cli.get(f"/api/sessions/{session_id}/messages")).json()
    return listed, messages


def _search(db, **kwargs):
    return json.loads(session_search(persistence=db, current_session_id=OTHER, **kwargs))


@pytest.mark.asyncio
async def test_archived_chat_keeps_its_transcript_but_is_not_listed(adapter, db):
    ids = _seed(db)
    before = [m.id for m in db.messages.read_transcript(DELETED)]

    listed, messages = await _archive(adapter)

    assert before == ids
    assert [m.id for m in db.messages.read_transcript(DELETED)] == before
    assert [m["content"] for m in messages["data"]][:2] == [f"My private {NEEDLE} notes", f"Noted the {NEEDLE} plan."]
    assert DELETED not in {s["id"] for s in listed["data"]}
    row = session_row(db, DELETED)
    assert (row["archived"], row["auto_archived"]) == (1, 0)


@pytest.mark.asyncio
async def test_session_search_from_another_chat_never_finds_it(adapter, db):
    ids = _seed(db)
    found = _search(db, query=NEEDLE)
    assert DELETED in {r["session_id"] for r in found["results"]}  # control: reachable before the delete

    await _archive(adapter)

    for query in (NEEDLE, f"Plan {NEEDLE}", f'"{NEEDLE}"'):
        assert DELETED not in json.dumps(_search(db, query=query)), query
    assert DELETED not in json.dumps(_search(db))  # browse
    read = _search(db, session_id=DELETED)
    assert read["success"] is False and NEEDLE not in json.dumps(read)
    scroll = _search(db, session_id=DELETED, around_message_id=ids[0])
    assert scroll["success"] is False and NEEDLE not in json.dumps(scroll)
    # Pairing a live session id with the archived chat's message id does not reach it either.
    cross = _search(db, session_id=OTHER, around_message_id=ids[0])
    assert NEEDLE not in json.dumps(cross)


@pytest.mark.asyncio
async def test_idle_auto_archive_stays_searchable(db):
    _seed(db)
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET started_at = started_at - 864000, ended_at = started_at - 863000,"
        " end_reason = 'session_reset' WHERE id = ?", (DELETED,)))
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET timestamp = timestamp - 864000 WHERE session_id = ?", (DELETED,)))

    assert run_auto_archive(db, idle_days=3, min_interval_hours=0)["archived"] >= 1
    row = session_row(db, DELETED)
    assert (row["archived"], row["auto_archived"]) == (1, 1)
    assert DELETED in {r["session_id"] for r in _search(db, query=NEEDLE)["results"]}


@pytest.mark.asyncio
async def test_hermes_own_passes_never_bring_it_back(adapter, db):
    _seed(db)
    await _archive(adapter)
    # The API's title lookup resurrects only a recoverable canonical "Bot Chat"; a Cloud chat's title never is.
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET ended_at = started_at, end_reason = 'agent_close' WHERE id = ?", (DELETED,)))
    async with TestClient(TestServer(_app(adapter))) as cli:
        by_title = await (await cli.get("/api/sessions", params={"title": f"Plan {NEEDLE}"})).json()
    assert by_title["data"] == []

    run_auto_archive(db, idle_days=0, min_interval_hours=0)
    db.sessions.reopen(DELETED)
    seed_messages(db, DELETED, {"role": "user", "content": f"late {NEEDLE} message"})

    row = session_row(db, DELETED)
    assert (row["archived"], row["auto_archived"]) == (1, 0)
    assert DELETED not in json.dumps(_search(db, query=NEEDLE))
    assert len(db.messages.read_transcript(DELETED)) == 3


@pytest.mark.asyncio
async def test_resume_refuses_an_archived_chat(adapter, db):
    from tests.gateway.test_resume_command import _make_event, _make_runner

    _seed(db)
    await _archive(adapter)
    event = _make_event(text=f"/resume {DELETED}")
    runner = _make_runner(session_db=db, current_session_id=OTHER, event=event)
    runner._resume_target_allowed = lambda *_a, **_k: _true()

    reply = await runner._handle_resume_command(event)

    runner.session_store.switch_session.assert_not_called()
    assert DELETED in reply  # the not-found copy names what was asked for


async def _true():
    return True


@pytest.mark.asyncio
async def test_erase_removes_a_rotated_compression_chain_whole(adapter, db):
    """The admin erase (DELETE) must not leave a continuation holding the conversation behind."""
    _seed(db)
    seed_session(db, "kosmi_deleted_chat_cont", "api_server", parent_session_id=DELETED)
    seed_messages(db, "kosmi_deleted_chat_cont", {"role": "user", "content": f"continued {NEEDLE}"})
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET ended_at = started_at, end_reason = 'compression' WHERE id = ?", (DELETED,)))
    await _archive(adapter)

    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await cli.delete(f"/api/sessions/{DELETED}")
        assert resp.status == 200, await resp.text()
        assert (await resp.json())["deleted"] is True

    assert db.sessions.get(DELETED) is None
    assert db.sessions.get("kosmi_deleted_chat_cont") is None
    leftover = raw_holder(db)._read_all(
        "SELECT COUNT(*) AS n FROM messages WHERE session_id IN (?, ?)", (DELETED, "kosmi_deleted_chat_cont"))
    assert leftover[0]["n"] == 0
    assert db.sessions.get(OTHER) is not None


@pytest.mark.asyncio
async def test_a_retained_chats_delegate_is_not_readable_either(adapter, db):
    _seed(db)
    seed_session(db, "kosmi_deleted_delegate", "subagent", parent_session_id=DELETED,
                 model_config={"_delegate_from": DELETED})
    ids = seed_messages(db, "kosmi_deleted_delegate", {"role": "assistant", "content": f"delegate saw {NEEDLE}"})
    assert _search(db, session_id="kosmi_deleted_delegate")["success"] is not False  # control

    await _archive(adapter)

    for kwargs in ({"session_id": "kosmi_deleted_delegate"},
                   {"session_id": "kosmi_deleted_delegate", "around_message_id": ids[0]}):
        result = _search(db, **kwargs)
        assert result["success"] is False and NEEDLE not in json.dumps(result), kwargs


@pytest.mark.asyncio
async def test_a_branch_of_a_retained_chat_keeps_its_own_visibility(adapter, db):
    _seed(db)
    seed_session(db, "kosmi_branch", "api_server", parent_session_id=DELETED,
                 model_config={"_branched_from": DELETED})
    ids = seed_messages(db, "kosmi_branch", {"role": "user", "content": "branchonly okapi"})

    await _archive(adapter)

    assert "kosmi_branch" in {r["session_id"] for r in _search(db, query="okapi")["results"]}
    assert _search(db, session_id="kosmi_branch")["success"] is not False
    assert _search(db, session_id="kosmi_branch", around_message_id=ids[0])["success"] is not False


@pytest.mark.asyncio
async def test_a_delegate_of_an_archived_branch_is_refused_everywhere(adapter, db):
    from tests.gateway.test_resume_command import _make_event, _make_runner

    _seed(db)
    seed_session(db, "kosmi_fork", "api_server", parent_session_id=DELETED,
                 model_config={"_branched_from": DELETED})
    seed_session(db, "kosmi_fork_delegate", "subagent", parent_session_id="kosmi_fork",
                 model_config={"_delegate_from": "kosmi_fork"})
    ids = seed_messages(db, "kosmi_fork_delegate", {"role": "assistant", "content": f"fork {NEEDLE}"})

    await _archive(adapter, "kosmi_fork")  # the original (DELETED) stays live

    for kwargs in ({"session_id": "kosmi_fork_delegate"},
                   {"session_id": "kosmi_fork_delegate", "around_message_id": ids[0]}):
        result = _search(db, **kwargs)
        assert result["success"] is False and f"fork {NEEDLE}" not in json.dumps(result), kwargs
    event = _make_event(text="/resume kosmi_fork_delegate --all")
    runner = _make_runner(session_db=db, current_session_id=OTHER, event=event)
    runner._resume_target_allowed = lambda *_a, **_k: _true()
    await runner._handle_resume_command(event)
    runner.session_store.switch_session.assert_not_called()


@pytest.mark.asyncio
async def test_an_unreadable_owner_fails_closed(adapter, db, monkeypatch):
    _seed(db)
    seed_session(db, "kosmi_deleted_delegate", "subagent", parent_session_id=DELETED,
                 model_config={"_delegate_from": DELETED})
    seed_messages(db, "kosmi_deleted_delegate", {"role": "assistant", "content": f"delegate saw {NEEDLE}"})
    await _archive(adapter)
    real_get = type(db.sessions).get

    def flaky_get(self, session_id, *args, **kwargs):
        if session_id == DELETED:
            raise RuntimeError("database is locked")
        return real_get(self, session_id, *args, **kwargs)

    monkeypatch.setattr(type(db.sessions), "get", flaky_get)
    result = _search(db, session_id="kosmi_deleted_delegate")
    assert result["success"] is False and NEEDLE not in json.dumps(result)


@pytest.mark.asyncio
async def test_erase_removes_staged_documents(adapter, db):
    from gateway.platforms.api_server import session_attachment_directory

    _seed(db)
    staged = session_attachment_directory(DELETED)
    staged.mkdir(parents=True, exist_ok=True)
    (staged / "abc-contract.pdf").write_bytes(b"%PDF private")
    kept = session_attachment_directory(OTHER)
    kept.mkdir(parents=True, exist_ok=True)
    (kept / "x-other.txt").write_text("other user's file")

    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await cli.delete(f"/api/sessions/{DELETED}")
        assert (await resp.json())["deleted"] is True

    assert not staged.exists()
    assert (kept / "x-other.txt").exists()
