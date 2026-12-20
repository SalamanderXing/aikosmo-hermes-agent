"""Use the real runner, accounting and local control socket with offline adapters."""
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gateway import kosmi_rollout as drain
from gateway.config import GatewayConfig, Platform


@pytest.fixture
def runner(monkeypatch, tmp_path):
    from gateway.run import GatewayRunner
    instance = GatewayRunner(GatewayConfig())
    instance._running = True
    monkeypatch.setattr(drain, '_owner', None)
    monkeypatch.setattr(drain, '_boot', None)
    monkeypatch.setattr(drain, '_stopping', False)
    # A long CI checkout plus the pytest node name can exceed sockaddr_un.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(drain, 'SOCKET', Path('control.sock'))
    monkeypatch.setattr(drain, 'stamp_hold', Mock())
    monkeypatch.setenv('KOSMI_SUPERVISOR_PID', '9999')
    instance.adapters = {
        Platform.API_SERVER: SimpleNamespace(_active_run_tasks={}, _inflight_agent_runs=0, _pending_agent_requests=0),
        Platform.WEBHOOK: SimpleNamespace(_coalescer=SimpleNamespace(pending={}), _background_tasks=set()),
    }
    yield instance
    instance._running = False


@pytest.mark.asyncio
async def test_rollout_blocks_admission_and_rechecks_at_commit(runner, monkeypatch):
    from gateway.platforms.webhook import WebhookAdapter
    from gateway.session_ingress import admit_message
    from cron import scheduler
    from hermes_cli.backend_retirement import retirement
    stopped = Mock()
    monkeypatch.setattr(drain.os, 'kill', stopped)
    command = lambda action: drain.command(runner, action, 'owner')
    with drain.admission() as entered:
        assert entered
        assert command('begin') == 'busy'
        assert (await WebhookAdapter._handle_webhook(None, None)).status == 503
        with drain.admission() as late:
            assert not late
    assert await admit_message(None, None)
    with retirement.work():
        assert command('poll') == 'busy'
    assert command('poll') == 'quiet'
    runner.adapters[Platform.API_SERVER]._pending_agent_requests = 1
    assert command('commit') == 'refused'
    runner.adapters[Platform.API_SERVER]._pending_agent_requests = 0
    runner.adapters[Platform.WEBHOOK]._coalescer.pending['event'] = True
    assert command('poll') == 'busy'
    runner.adapters[Platform.WEBHOOK]._coalescer.pending.clear()
    monkeypatch.setattr(scheduler, 'get_running_job_details', lambda: [{'restart_safe': False}])
    assert command('commit') == 'refused'
    stopped.assert_not_called()
    monkeypatch.setattr(scheduler, 'get_running_job_details', list)
    assert drain.command(runner, 'release', 'other') == 'conflict'
    assert command('commit') == 'armed 9999'
    stopped.assert_not_called()
    assert command('release') == 'stopping'


@pytest.mark.asyncio
async def test_socket_orphan_recovers(runner, monkeypatch):
    server = asyncio.create_task(drain.serve(runner))
    async def send(action):
        reader, writer = await asyncio.open_unix_connection(drain.SOCKET)
        writer.write(f'{action} owner\n'.encode())
        answer = await reader.readline()
        writer.close()
        await writer.wait_closed()
        return answer.strip()
    try:
        async with asyncio.timeout(3):
            while not drain.SOCKET.exists():
                await asyncio.sleep(.01)
            assert await send('health') == b'ready'
            assert await send('begin') == b'quiet'
            monkeypatch.setattr(drain, '_deadline', 0)
            assert await send('commit') == b'conflict'
            assert await send('health') == b'ready'
            assert not runner._external_drain_active
    finally:
        server.cancel()
        with pytest.raises(asyncio.CancelledError):
            await server


@pytest.mark.asyncio
async def test_entered_work_can_commit_after_hold_but_external_writer_cannot(runner):
    from persistence.core.errors import AuthorityRefusal

    @drain.producer
    async def submit():
        return 'committed'

    with drain.admission() as entered:
        assert entered
        assert drain.command(runner, 'begin', 'owner') == 'busy'
        assert await submit() == 'committed'
    with pytest.raises(AuthorityRefusal):
        await submit()
    assert drain.command(runner, 'poll', 'owner') == 'quiet'
    assert drain.command(runner, 'release', 'owner') == 'released'
    assert await submit() == 'committed'


def test_unwritable_cron_hold_vetoes_stop(runner, monkeypatch):
    stopped = Mock()
    monkeypatch.setattr(drain.os, 'kill', stopped)
    assert drain.command(runner, 'begin', 'owner') == 'quiet'
    drain.stamp_hold.side_effect = OSError('unwritable')
    with pytest.raises(OSError):
        drain.command(runner, 'commit', 'owner')
    stopped.assert_not_called()
    assert drain.command(runner, 'release', 'owner') == 'released'


@pytest.mark.asyncio
async def test_staged_gateway_and_process_watchers(runner, monkeypatch, tmp_path):
    from tools.process_registry import process_registry
    monkeypatch.setattr(drain, '_boot', 'owner')
    monkeypatch.setattr(drain, '_boot_until', drain.time.time() + 60)
    monkeypatch.setattr(drain, '_activated', tmp_path / 'activated')
    command = lambda action: drain.command(runner, action, 'owner')
    assert command('health') == 'staged'
    with drain.admission() as allowed:
        assert not allowed
    assert drain.command(runner, 'activate', 'other') == 'conflict'
    assert command('activate') == 'ready'
    monkeypatch.setattr(process_registry, 'has_any_active', lambda: True)
    assert command('begin') == 'busy'
    monkeypatch.setattr(process_registry, 'has_any_active', lambda: False)
    runner._live_process_watchers = {'detached'}
    assert command('poll') == 'busy'
    runner._live_process_watchers.clear()
    delivering = asyncio.Event()
    finish = asyncio.Event()

    @drain.continuation
    async def deliver():
        delivering.set()
        await finish.wait()
        with drain.admission(continuation=True) as allowed:
            assert allowed

    task = asyncio.create_task(deliver())
    await delivering.wait()
    assert command('commit') == 'refused'
    finish.set()
    await task
    assert command('poll') == 'quiet'


@pytest.mark.asyncio
async def test_buffered_native_followup_survives_hold(monkeypatch, tmp_path):
    from tests.gateway.test_busy_burst_serial_reader import _busy_owner, _signal, _photo
    adapter, source = _signal(monkeypatch)
    owner = await _busy_owner(monkeypatch, adapter, source)
    await adapter.handle_message(_photo(source, tmp_path, 1))
    assert owner.key in adapter._shared_bursts
    monkeypatch.setattr(drain, '_owner', 'hold')
    owner.runner._external_drain_active = True
    late = _photo(source, tmp_path, 2)
    await adapter.handle_message(late)
    assert not late._gateway_accepted
    assert await owner.settle(2) == [('', 1)]


@pytest.mark.asyncio
async def test_abandoned_stop_handshake_releases_gateway_without_signalling(runner, monkeypatch):
    from tests.waiting import async_wait_until
    stop = Mock()
    monkeypatch.setattr(drain.os, 'kill', stop)
    server = asyncio.create_task(drain.serve(runner))
    try:
        await async_wait_until(drain.SOCKET.exists, timeout=3, what='control socket')
        assert drain.command(runner, 'begin', 'owner') == 'quiet'
        reader, writer = await asyncio.open_unix_connection(drain.SOCKET)
        writer.write(b'commit owner\n')
        assert await reader.readline() == b'armed 9999\n'
        assert drain.command(runner, 'release', 'owner') == 'stopping'
        writer.close()
        await writer.wait_closed()
        await async_wait_until(lambda: not drain.held(), timeout=3, what='abandoned handshake')
        assert drain.command(runner, 'health', 'owner') == 'ready'
        stop.assert_not_called()
    finally:
        server.cancel()
        with pytest.raises(asyncio.CancelledError):
            await server


@pytest.mark.asyncio
async def test_live_clarification_during_hold_does_not_buffer_a_new_turn(monkeypatch):
    from gateway.platforms.event import MessageEvent
    from tests.gateway.test_busy_burst_serial_reader import _busy_owner, _signal
    from tools import clarify_gateway
    adapter, source = _signal(monkeypatch)
    owner = await _busy_owner(monkeypatch, adapter, source)
    monkeypatch.setattr(drain, '_owner', 'hold')
    owner.runner._external_drain_active = True
    entry = clarify_gateway.register('pending', owner.key, 'Pick one', ['first', 'second'])
    try:
        await adapter.handle_message(MessageEvent(text='2', source=source, message_id='answer'))
        await adapter.handle_message(MessageEvent(text='new', source=source, message_id='late'))
        assert entry.response == 'second'
    finally:
        clarify_gateway.clear_session(owner.key)
        assert await owner.settle(1) == []
