"""Use the real runner, accounting and local control socket with offline adapters."""
import asyncio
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
    monkeypatch.setattr(drain, '_stopping', False)
    monkeypatch.setattr(drain, 'SOCKET', tmp_path / 'control.sock')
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
    assert command('commit') == 'stopping'
    stopped.assert_called_once()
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
        await asyncio.gather(server, return_exceptions=True)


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
