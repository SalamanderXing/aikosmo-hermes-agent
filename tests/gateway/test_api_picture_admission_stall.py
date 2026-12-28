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


def test_inline_committed_and_refused_picture_turns_survive_cleanup_error(api, owner, monkeypatch, caplog):
    """Inline run_steps must log and continue when post-admission cleanup raises, never turning a
    committed admission into an error or masking a refusal."""
    from persistence import PermanentStoreError

    store = owner.persistence
    monkeypatch.setattr(
        store.admissions, 'held_media', lambda *, media_root: (_ for _ in ()).throw(PermanentStoreError('corrupt ref'))
    )
    _, _, row = admit_api_turn(
        api, session_id='inline-ok', request_id='k1', user_message=_image(PNG + b'inline-ok'), conversation_history=[]
    )
    assert row['status'] == 'queued'
    assert store.admissions.get(admission_id=row['admission_id']) is not None
    assert Path(restore_native_media(row['payload']['api_turn_v1']['media'])[0]).read_bytes() == PNG + b'inline-ok'

    with pytest.raises(AuthorityRefusal, match='admission_conflict'):
        admit_api_turn(
            api,
            session_id='inline-ok',
            request_id='k1',
            user_message=_image(PNG + b'inline-conflict'),
            conversation_history=[],
        )
    assert 'Post-admission cleanup failed' in caplog.text


@pytest.mark.asyncio
async def test_async_committed_picture_turn_survives_cleanup_error_and_runs(api, owner, monkeypatch, caplog):
    """A cleanup failure (e.g. PermanentStoreError from held_media) after commit must still return
    the admission so the caller observes and runs the turn."""
    from gateway.session_api_turn import run_api_turn
    from gateway.session_runtime_workers import join_authority_work
    from persistence import PermanentStoreError

    store = owner.persistence
    monkeypatch.setattr(
        store.admissions, 'held_media', lambda *, media_root: (_ for _ in ()).throw(PermanentStoreError('corrupt ref'))
    )

    async def handle(event):
        from gateway.session_results import execution_result

        execution_result.get()['result'] = {'final_response': 'saw image', 'messages': []}
        return 'saw image'

    owner.runner._handle_message = handle
    result, _usage = await asyncio.wait_for(
        run_api_turn(
            api,
            session_id='async-ok',
            request_id='async-k1',
            user_message=_image(PNG + b'async-ok'),
            conversation_history=[],
        ),
        timeout=5.0,
    )
    assert result['final_response'] == 'saw image'
    await join_authority_work(owner, 5.0)
    assert 'Post-admission cleanup failed' in caplog.text


@pytest.mark.asyncio
async def test_cancelled_caller_still_schedules_committed_picture_turn_when_cleanup_raises(api, owner, monkeypatch):
    """If the caller cancels while commit is in flight and post-admission cleanup then raises,
    the orphaned callback must still schedule the committed turn."""
    from gateway.session_runtime_workers import mutation_tasks
    from persistence import PermanentStoreError

    store = owner.persistence
    real_admit = store.admissions.admit
    in_admit, allow_admit = threading.Event(), threading.Event()
    scheduled = []

    def parked_admit(*args, **kwargs):
        in_admit.set()
        assert allow_admit.wait(10)
        return real_admit(*args, **kwargs)

    monkeypatch.setattr(store.admissions, 'admit', parked_admit)
    monkeypatch.setattr(
        store.admissions, 'held_media', lambda *, media_root: (_ for _ in ()).throw(PermanentStoreError('corrupt ref'))
    )
    monkeypatch.setattr(owner, '_schedule', lambda ref: scheduled.append(ref.session_id))

    caller = asyncio.create_task(
        admit_api_turn_async(
            api,
            session_id='orphan-pic',
            request_id='orphan-k1',
            user_message=_image(PNG + b'orphan-ok'),
            conversation_history=[],
        )
    )
    try:
        await async_wait_until(in_admit.is_set, timeout=5, what='admit in flight')
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
    finally:
        allow_admit.set()

    await async_wait_until(lambda: not mutation_tasks(owner), timeout=5, what='orphaned drive completion')
    assert scheduled == ['orphan-pic']


@pytest.mark.asyncio
async def test_cancelled_drive_keeps_refused_cleanup_tracked_and_preserves_refusal(api, owner, monkeypatch):
    """Cancelling the tracked drive while post-refusal cleanup is running must keep the cleanup
    thread counted as owner work until it returns and must not replace the refusal."""
    from gateway.session_runtime_workers import join_authority_work, mutation_tasks

    admit_api_turn(
        api, session_id='chat', request_id='dup-key', user_message=_image(PNG + b'seed'), conversation_history=[]
    )
    store = owner.persistence
    real_history = store.admissions.history_mentions
    entered, release_scan = threading.Event(), threading.Event()

    def blocked_history(references):
        entered.set()
        assert release_scan.wait(10)
        return real_history(references)

    monkeypatch.setattr(store.admissions, 'history_mentions', blocked_history)
    refused_task = asyncio.create_task(
        admit_api_turn_async(
            api,
            session_id='chat',
            request_id='dup-key',
            user_message=_image(PNG + b'cancel-during-refusal'),
            conversation_history=[],
        )
    )
    try:
        await async_wait_until(entered.is_set, timeout=5, what='refused cleanup thread')
        for tracked in list(mutation_tasks(owner)):
            tracked.cancel()
        # The caller must still see the refusal, never CancelledError from cleanup cancellation.
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await asyncio.wait_for(refused_task, timeout=2.0)
        # Cleanup thread is still running, so ownership/shutdown must still count it.
        assert mutation_tasks(owner), 'cleanup thread stopped being tracked after drive cancellation'
        with pytest.raises(TimeoutError):
            await join_authority_work(owner, 0.1)
    finally:
        release_scan.set()
        await asyncio.gather(refused_task, return_exceptions=True)

    await join_authority_work(owner, 5.0)
    assert mutation_tasks(owner) == []


@pytest.mark.asyncio
async def test_cancelled_drive_after_commit_still_runs_turn_and_tracks_cleanup(api, owner, monkeypatch):
    """Once a picture turn commits, cleanup runs as separate background tracked work: cancelling
    tracked tasks while cleanup is blocked keeps the cleanup thread counted until it exits AND the
    committed turn still runs (never stranded queued)."""
    from gateway.session_api_turn import run_api_turn
    from gateway.session_runtime_workers import join_authority_work, mutation_tasks

    store = owner.persistence
    real_held = store.admissions.held_media
    entered, release_held = threading.Event(), threading.Event()

    def blocked_held(*, media_root):
        entered.set()
        assert release_held.wait(10)
        return real_held(media_root=media_root)

    async def handle(event):
        from gateway.session_results import execution_result

        execution_result.get()['result'] = {'final_response': 'ran after cancel', 'messages': []}
        return 'ran after cancel'

    owner.runner._handle_message = handle
    monkeypatch.setattr(store.admissions, 'held_media', blocked_held)
    real_schedule = owner._schedule
    deferred_schedules = []
    monkeypatch.setattr(owner, '_schedule', deferred_schedules.append)
    turn_task = asyncio.create_task(
        run_api_turn(
            api,
            session_id='cancel-ok',
            request_id='cancel-ok-1',
            user_message=_image(PNG + b'cancel-ok'),
            conversation_history=[],
        )
    )
    try:
        await async_wait_until(entered.is_set, timeout=5, what='accepted cleanup thread')
        for tracked in list(mutation_tasks(owner)):
            tracked.cancel()
        await asyncio.sleep(0)
        assert deferred_schedules, 'committed turn was never scheduled after cleanup started'
        monkeypatch.setattr(owner, '_schedule', real_schedule)
        for ref in deferred_schedules:
            real_schedule(ref)
        result, _usage = await asyncio.wait_for(turn_task, timeout=5.0)
        assert result['final_response'] == 'ran after cancel'
        rows = store.admissions.list(session_id='cancel-ok', pending_only=False)
        assert len(rows) == 1 and rows[0].status == 'terminal'
        assert mutation_tasks(owner), 'accepted cleanup thread stopped being tracked after cancellation'
        with pytest.raises(TimeoutError):
            await join_authority_work(owner, 0.1)
    finally:
        release_held.set()
        await asyncio.gather(turn_task, return_exceptions=True)

    await join_authority_work(owner, 5.0)
    assert mutation_tasks(owner) == []


@pytest.mark.asyncio
async def test_blocked_cleanup_does_not_delay_admission_or_drop_first_stream_delta(api, owner, monkeypatch):
    """A blocked post-commit cleanup must not delay returning the admission; the picture turn
    attaches its stream observer before a following text turn in the same session can trigger the
    drain, so the observer receives the very first delta."""
    from gateway.session_api_turn import run_api_turn
    from gateway.session_runtime_workers import join_authority_work

    store = owner.persistence
    real_held = store.admissions.held_media
    entered, release_held = threading.Event(), threading.Event()

    def blocked_held(*, media_root):
        entered.set()
        assert release_held.wait(10)
        return real_held(media_root=media_root)

    async def handle(event):
        from gateway.session_results import execution_result

        gen = owner.executing['same-chat']
        owner.publish_execution('same-chat', gen, 'message.delta', {'text': 'first-'})
        owner.publish_execution('same-chat', gen, 'message.delta', {'text': 'second'})
        execution_result.get()['result'] = {'final_response': 'first-second', 'messages': []}
        return 'first-second'

    owner.runner._handle_message = handle
    monkeypatch.setattr(store.admissions, 'held_media', blocked_held)

    pic_deltas = []
    pic_turn = asyncio.create_task(
        run_api_turn(
            api,
            session_id='same-chat',
            request_id='pic-stream',
            user_message=_image(PNG + b'stream-first-delta'),
            conversation_history=[],
            stream_delta_callback=pic_deltas.append,
        )
    )
    txt_turn = None
    try:
        await async_wait_until(entered.is_set, timeout=5, what='picture post-commit cleanup started')
        # A second text turn in the same session arrives while cleanup is still blocked.
        txt_turn = asyncio.create_task(
            run_api_turn(
                api,
                session_id='same-chat',
                request_id='txt-after-pic',
                user_message='follow up',
                conversation_history=[],
            )
        )
        (pic_res, _), (txt_res, _) = await asyncio.wait_for(asyncio.gather(pic_turn, txt_turn), timeout=5.0)
        assert pic_res['final_response'] == 'first-second'
        assert txt_res['final_response'] == 'first-second'
        assert pic_deltas == ['first-', 'second'], f'lost stream delta while waiting on cleanup: {pic_deltas}'
    finally:
        release_held.set()
        pending = [pic_turn, *([txt_turn] if txt_turn is not None else [])]
        await asyncio.gather(*pending, return_exceptions=True)

    await join_authority_work(owner, 5.0)


def test_capture_same_bytes_survives_concurrent_unlink_before_lease(api, owner, monkeypatch):
    """If a concurrent cleanup unlinks the existing content-addressed file (and removes its digest
    dir) between _capture_file seeing target.exists() and acquiring _lease_lock, commit_api_images
    must republish the bytes rather than raising storage_unavailable; a genuinely corrupt existing
    file still fails."""
    import gateway.session_ingress_media as media_mod
    from gateway.session_api_media import commit_api_images
    from gateway.session_ingress_media import capture_lease

    payload = PNG + b'raced-unlink-before-lease'
    with capture_lease():
        first = commit_api_images(_image(payload))
    target = Path(first[0]['path'])
    assert target.exists()

    real_restore = media_mod.restore_native_media
    unlinked = []

    def unlink_on_first_verify(references):
        if not unlinked and Path(references[0]['path']) == target:
            unlinked.append(True)
            target.unlink()
            target.parent.rmdir()
        return real_restore(references)

    monkeypatch.setattr(media_mod, 'restore_native_media', unlink_on_first_verify)
    with capture_lease():
        second = commit_api_images(_image(payload))
    assert unlinked == [True]
    assert second == first
    assert target.read_bytes() == payload

    # A genuinely corrupt file that remains on disk must still be rejected.
    monkeypatch.setattr(media_mod, 'restore_native_media', real_restore)
    target.write_bytes(b'corrupted-bytes')
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        with capture_lease():
            commit_api_images(_image(payload))


def test_commit_api_images_survives_digest_dir_rmdir_during_mkdir_eexist(api, owner, monkeypatch):
    """Digest-directory creation in capture_native_media must happen only inside _lease_lock so a
    concurrent cleanup cannot rmdir the directory between os.mkdir's EEXIST and Path.mkdir's
    is_dir check."""
    import os

    import gateway.session_ingress_media as media_mod
    from gateway.session_api_media import commit_api_images
    from gateway.session_ingress_media import capture_lease

    payload = PNG + b'raced-mkdir-eexist'
    with capture_lease():
        first = commit_api_images(_image(payload))
    target = Path(first[0]['path'])
    digest_dir = target.parent
    assert target.exists() and digest_dir.is_dir()

    real_mkdir = Path.mkdir
    raced = []

    def racing_mkdir(self, mode=0o777, parents=False, exist_ok=False):
        if self.resolve() == digest_dir and not raced:
            raced.append(True)
            try:
                os.mkdir(self, mode)
            except FileExistsError:
                # Simulate a concurrent _unlink_unheld acquiring _lease_lock between EEXIST and
                # Path.mkdir's is_dir() check.
                def cleanup_if_unlocked():
                    if media_mod._lease_lock.acquire(blocking=False):
                        try:
                            target.unlink(missing_ok=True)
                            digest_dir.rmdir()
                        finally:
                            media_mod._lease_lock.release()

                worker = threading.Thread(target=cleanup_if_unlocked)
                worker.start()
                worker.join(timeout=5)
                if not exist_ok or not self.is_dir():
                    raise
            return
        return real_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, 'mkdir', racing_mkdir)
    with capture_lease():
        second = commit_api_images(_image(payload))
    assert raced == [True]
    assert second == first
    assert target.read_bytes() == payload


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['committed-touched', 'uncommitted-lease'])
async def test_refused_picture_cleanup_after_unheld_snapshot_respects_lease_and_touched(
    api, owner, monkeypatch, mode
):
    """When a second API capture for the same bytes starts AFTER unheld_media has already read its
    held set (so the path is absent from found.held) and BEFORE _unlink_unheld runs, the lease and
    touched checks in _unlink_unheld must keep the second turn's bytes intact."""
    admit_api_turn(
        api, session_id='chat', request_id='dup-key', user_message=_image(PNG + b'seed'), conversation_history=[]
    )
    shared_bytes = PNG + f'after-snapshot-{mode}'.encode()
    store = owner.persistence
    real_unheld = store.admissions.unheld_media
    real_admit = store.admissions.admit
    loop = asyncio.get_running_loop()
    triggered = []
    accepted_future = []
    in_admit, allow_admit = threading.Event(), threading.Event()

    def parked_admit(*args, **kwargs):
        if mode == 'uncommitted-lease' and kwargs.get('request_id') == 'winner-1':
            in_admit.set()
            assert allow_admit.wait(10)
        return real_admit(*args, **kwargs)

    def unheld_then_start_second_capture(references, **kwargs):
        found = real_unheld(references, **kwargs)
        if not triggered:
            triggered.append(True)
            # Confirm the path really is unheld in the snapshot (otherwise the test wouldn't
            # exercise _leases / touched in _unlink_unheld).
            assert found.candidates and all(ref['path'] not in found.held for ref in found.candidates)
            fut = asyncio.run_coroutine_threadsafe(
                admit_api_turn_async(
                    api,
                    session_id='winner-chat',
                    request_id='winner-1',
                    user_message=_image(shared_bytes),
                    conversation_history=[],
                ),
                loop,
            )
            accepted_future.append(fut)
            if mode == 'committed-touched':
                fut.result(10)  # committed + lease dropped before _unlink_unheld -> only `touched` guards it
            else:
                assert in_admit.wait(10), 'second capture did not reach admit while holding its lease'
        return found

    monkeypatch.setattr(store.admissions, 'admit', parked_admit)
    monkeypatch.setattr(store.admissions, 'unheld_media', unheld_then_start_second_capture)

    try:
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await asyncio.wait_for(
                admit_api_turn_async(
                    api,
                    session_id='chat',
                    request_id='dup-key',
                    user_message=_image(shared_bytes),
                    conversation_history=[],
                ),
                timeout=10.0,
            )
    finally:
        allow_admit.set()

    assert triggered == [True] and len(accepted_future) == 1
    _, _, accepted_row = await asyncio.to_thread(accepted_future[0].result, 10)
    media = accepted_row['payload']['api_turn_v1']['media']
    assert Path(restore_native_media(media)[0]).read_bytes() == shared_bytes
