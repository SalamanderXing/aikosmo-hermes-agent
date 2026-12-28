"""Accepted API picture turns must not scan message history or block concurrent admissions."""
import asyncio
import base64
from pathlib import Path
import threading

import pytest

from gateway.session_api_turn import admit_api_turn, admit_api_turn_async
from gateway.session_ingress_media import (
    _media_root,
    collect_unheld_api_images,
    release_unheld_media,
    restore_native_media,
)
from persistence.core.errors import AuthorityRefusal
from session_retention import after_sessions_removed
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import async_wait_until

PNG = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII='
)


def _image(data: bytes):
    return [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(data).decode()}}]


def _retained_files():
    return sorted(p for p in _media_root().glob('*/*') if p.is_file()) if _media_root().exists() else []


def _settle(owner, session_id: str):
    claimed = owner.persistence.admissions.claim(epoch=owner.epoch, session_id=session_id)
    assert claimed is not None
    return owner.persistence.admissions.settle(
        epoch=owner.epoch, admission_id=claimed.admission_id, generation=claimed.generation, outcome='completed'
    )


def _delete_chat(owner, session_id: str):
    store = owner.persistence
    removed = store.sessions.delete(session_id, media_root=str(_media_root()))
    after_sessions_removed(store, store.scope.profile_dir, removed, reason='delete', primary=session_id)
    collect_unheld_api_images(store)


@pytest.mark.asyncio
async def test_accepted_picture_turn_skips_history_search_and_does_not_block_concurrent_admission(
    api, owner, monkeypatch
):
    """An accepted API picture turn holds its own image, so release_unheld_media must skip
    history_mentions and never stall a concurrent API message behind a slow message scan."""
    store = owner.persistence
    real_history = store.admissions.history_mentions
    calls = []
    release_scan = threading.Event()

    def slow_history(references):
        calls.append([ref['path'] for ref in references])
        release_scan.wait(5)
        return real_history(references)

    monkeypatch.setattr(store.admissions, 'history_mentions', slow_history)
    try:
        pic_task = asyncio.create_task(
            admit_api_turn_async(
                api,
                session_id='pic-chat',
                request_id='pic-1',
                user_message=_image(PNG + b'accepted'),
                conversation_history=[],
            )
        )
        other_task = asyncio.create_task(
            admit_api_turn_async(
                api,
                session_id='other-chat',
                request_id='other-1',
                user_message='concurrent text message',
                conversation_history=[],
            )
        )
        (_, _, pic_row), (_, _, other_row) = await asyncio.wait_for(asyncio.gather(pic_task, other_task), timeout=2.0)
    finally:
        release_scan.set()
        await asyncio.gather(pic_task, other_task, return_exceptions=True)

    assert calls == [], f'accepted picture turn must not start history_mentions, got {calls}'
    assert pic_row['status'] == 'queued'
    assert other_row['status'] == 'queued'
    media = pic_row['payload']['api_turn_v1']['media']
    assert Path(restore_native_media(media)[0]).read_bytes() == PNG + b'accepted'


@pytest.mark.asyncio
async def test_refused_picture_turn_releases_lock_before_history_search(api, owner, monkeypatch):
    """A refused API picture turn still cleans up its unheld capture, but its history scan runs
    outside _api_admissions (and _ordered_writes) so other API messages admit without waiting."""
    admit_api_turn(
        api, session_id='chat', request_id='dup-key', user_message=_image(PNG + b'first'), conversation_history=[]
    )
    store = owner.persistence
    real_history = store.admissions.history_mentions
    entered, release_scan = threading.Event(), threading.Event()

    def blocked_history(references):
        entered.set()
        assert release_scan.wait(10), 'test did not release blocked history search'
        return real_history(references)

    monkeypatch.setattr(store.admissions, 'history_mentions', blocked_history)
    refused_task = asyncio.create_task(
        admit_api_turn_async(
            api,
            session_id='chat',
            request_id='dup-key',
            user_message=_image(PNG + b'refused-fresh'),
            conversation_history=[],
        )
    )
    try:
        await async_wait_until(entered.is_set, timeout=5, what='refused picture turn history scan')
        _, _, other_row = await asyncio.wait_for(
            admit_api_turn_async(
                api,
                session_id='other-chat',
                request_id='other-during-refusal',
                user_message='must not wait for refused history scan',
                conversation_history=[],
            ),
            timeout=2.0,
        )
        assert other_row['status'] == 'queued'
    finally:
        release_scan.set()
        if not refused_task.done():
            await asyncio.gather(refused_task, return_exceptions=True)

    with pytest.raises(AuthorityRefusal, match='admission_conflict'):
        refused_task.result()
    assert len(_retained_files()) == 1


@pytest.mark.asyncio
async def test_refused_picture_cleanup_outside_lock_keeps_concurrent_capture_for_same_bytes(
    api, owner, monkeypatch
):
    """While a refused picture turn is running release_unheld_media outside _api_admissions, a new
    API turn admitting the exact same image bytes must keep its bytes intact."""
    admit_api_turn(
        api, session_id='chat', request_id='dup-key', user_message=_image(PNG + b'seed'), conversation_history=[]
    )
    shared_bytes = PNG + b'raced-same-bytes'
    store = owner.persistence
    real_history = store.admissions.history_mentions
    entered, release_scan = threading.Event(), threading.Event()

    def blocked_history(references):
        entered.set()
        assert release_scan.wait(10), 'test did not release blocked history search'
        return real_history(references)

    monkeypatch.setattr(store.admissions, 'history_mentions', blocked_history)
    refused_task = asyncio.create_task(
        admit_api_turn_async(
            api,
            session_id='chat',
            request_id='dup-key',
            user_message=_image(shared_bytes),
            conversation_history=[],
        )
    )
    try:
        await async_wait_until(entered.is_set, timeout=5, what='refused turn in history scan')
        # A new accepted turn with the exact same bytes admits while the refused cleanup is in flight.
        _, _, accepted_row = await asyncio.wait_for(
            admit_api_turn_async(
                api,
                session_id='winner-chat',
                request_id='winner-1',
                user_message=_image(shared_bytes),
                conversation_history=[],
            ),
            timeout=2.0,
        )
    finally:
        release_scan.set()
        if not refused_task.done():
            await asyncio.gather(refused_task, return_exceptions=True)

    with pytest.raises(AuthorityRefusal, match='admission_conflict'):
        refused_task.result()
    media = accepted_row['payload']['api_turn_v1']['media']
    assert Path(restore_native_media(media)[0]).read_bytes() == shared_bytes


def test_refused_turn_reusing_held_picture_skips_history_search_and_keeps_bytes(api, owner, monkeypatch):
    """A refused API turn reusing bytes another admission holds keeps them and skips history_mentions."""
    kept = admit_api_turn(
        api, session_id='holder', request_id='h1', user_message=_image(PNG + b'held-bytes'), conversation_history=[]
    )[2]['payload']['api_turn_v1']['media']
    admit_api_turn(
        api, session_id='chat', request_id='dup', user_message=_image(PNG + b'orig'), conversation_history=[]
    )
    store = owner.persistence
    calls = []
    real_history = store.admissions.history_mentions
    monkeypatch.setattr(
        store.admissions, 'history_mentions', lambda refs: (calls.append(len(refs)), real_history(refs))[1]
    )
    with pytest.raises(AuthorityRefusal, match='admission_conflict'):
        admit_api_turn(
            api, session_id='chat', request_id='dup', user_message=_image(PNG + b'held-bytes'), conversation_history=[]
        )
    assert calls == []
    assert Path(restore_native_media(kept)[0]).read_bytes() == PNG + b'held-bytes'


def test_picture_named_only_in_history_is_preserved(api, owner):
    """A picture not held by any admission but named in a surviving transcript row stays on disk."""
    _, _, row = admit_api_turn(
        api, session_id='origin', request_id='t1', user_message=_image(PNG + b'history-only'), conversation_history=[]
    )
    media = row['payload']['api_turn_v1']['media']
    path = Path(media[0]['path'])
    _settle(owner, 'origin')
    seed_session(owner.persistence, 'survivor', 'api_server')
    seed_messages(owner.persistence, 'survivor', {'role': 'user', 'content': f'[Image attached at: {path}]'})
    _delete_chat(owner, 'origin')
    assert path.read_bytes() == PNG + b'history-only'
    assert release_unheld_media(owner.persistence, media) == 0
    assert path.exists()


def test_exact_retry_skips_history_search_when_live_and_cleans_when_retired(api, owner, monkeypatch):
    """Live exact retries (queued or settled) hold their image and skip history_mentions;
    an exact retry of a deleted chat replays its tombstone and drops the freshly staged bytes."""
    store = owner.persistence
    real_history = store.admissions.history_mentions
    calls = []
    monkeypatch.setattr(
        store.admissions, 'history_mentions', lambda refs: (calls.append(len(refs)), real_history(refs))[1]
    )

    kwargs = dict(
        session_id='retry-chat',
        request_id='retry-key',
        user_message=_image(PNG + b'retry-bytes'),
        conversation_history=[],
    )
    _, _, first = admit_api_turn(api, **kwargs)
    _, _, live_retry = admit_api_turn(api, **kwargs)
    assert live_retry['admission_id'] == first['admission_id']
    _settle(owner, 'retry-chat')
    _, _, settled_retry = admit_api_turn(api, **kwargs)
    assert settled_retry['admission_id'] == first['admission_id']
    assert calls == [], 'accepted turn and its live/settled retries must not scan history'
    path = Path(first['payload']['api_turn_v1']['media'][0]['path'])
    assert path.exists()

    # Delete the chat -> image is collected; exact retry replays tombstone and does not leave bytes behind.
    _delete_chat(owner, 'retry-chat')
    assert not path.exists()
    _, _, retired_retry = admit_api_turn(api, **kwargs)
    assert retired_retry['admission_id'] == first['admission_id']
    assert not path.exists()


def test_two_turns_with_same_picture_keep_bytes_until_last_owner_deleted(api, owner, monkeypatch):
    """Two turns sharing the same picture bytes keep the file while either chat exists, and deleting
    the first chat does not trigger a history scan for the still-held image."""
    shared = _image(PNG + b'shared-two-turns')
    _, _, row_a = admit_api_turn(api, session_id='chat-a', request_id='a1', user_message=shared, conversation_history=[])
    _, _, row_b = admit_api_turn(api, session_id='chat-b', request_id='b1', user_message=shared, conversation_history=[])
    media = row_a['payload']['api_turn_v1']['media']
    assert row_b['payload']['api_turn_v1']['media'] == media
    path = Path(media[0]['path'])
    _settle(owner, 'chat-a')
    _settle(owner, 'chat-b')

    store = owner.persistence
    real_history = store.admissions.history_mentions
    calls = []
    monkeypatch.setattr(
        store.admissions, 'history_mentions', lambda refs: (calls.append(len(refs)), real_history(refs))[1]
    )

    _delete_chat(owner, 'chat-a')
    assert path.read_bytes() == PNG + b'shared-two-turns'
    assert calls == [], 'deleting chat-a must skip history_mentions while chat-b still holds the image'

    _delete_chat(owner, 'chat-b')
    assert not path.exists()
    assert len(calls) >= 1, 'deleting the last holder must check history before unlinking'
