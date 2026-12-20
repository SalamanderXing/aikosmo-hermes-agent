"""Reversible, process-local admission control for the Kosmi container."""
import asyncio
import contextlib
import contextvars
import functools
import os
import signal
import threading
import time
from pathlib import Path

SOCKET = Path('/run/kosmi-drain.sock')
_lock = threading.Lock()
_owner = None
_deadline = 0.
_stopping = False
_active = 0
_entered = contextvars.ContextVar("kosmi_admitted", default=False)


def held():
    return _owner is not None


@contextlib.contextmanager
def admission(*, continuation=False):
    """Cover the handoff to the normal job registry, including off-loop cron dispatch."""
    global _active
    with _lock:
        allowed = not held() or (continuation and _entered.get() and not _stopping)
        if allowed:
            _active += 1
    token = _entered.set(allowed)
    try:
        yield allowed
    finally:
        _entered.reset(token)
        if allowed:
            with _lock:
                _active -= 1


def producer(fn):
    """Cover both the wait for the session writer and the durable commit."""
    @functools.wraps(fn)
    async def wrapped(*args, **kwargs):
        from persistence.core.errors import AuthorityRefusal
        with admission(continuation=True) as allowed:
            if not allowed:
                raise AuthorityRefusal('runtime_draining')
            return await fn(*args, **kwargs)
    return wrapped


def background(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with admission() as allowed:
            if allowed:
                return fn(*args, **kwargs)
    return wrapped


async def watch_events(runner):
    from t3_events import poll, deliver_pending
    while runner._running:
        with admission() as allowed:
            if allowed:
                await asyncio.to_thread(poll)
                await deliver_pending(runner)
        await asyncio.sleep(15)


def busy(runner):
    from cron.scheduler import get_running_job_details
    from gateway.config import Platform
    from gateway.platforms.api_server_runs import api_worker_live_count
    from gateway.session_authorities import all_authorities
    from gateway.session_runtime_workers import physical_workers
    from hermes_cli.backend_retirement import retirement
    from tools.async_delegation import active_count
    # A tick reserves retirement.work before checking can_dispatch; read it
    # before the ledger to cover the last tick handing a job to the pool.
    if (_active or retirement.active_count() or get_running_job_details()
            or runner._active_work_count() or api_worker_live_count() or active_count()):
        return True
    for authority in all_authorities(runner):
        if authority.pending_deliveries or list(physical_workers(authority)) or any(
                live.task and not live.task.done() for live in authority.sessions.values()):
            return True
    for adapter in runner.adapters.values():
        if getattr(adapter, '_active_sessions', {}) or getattr(adapter, '_pending_messages', {}):
            return True
    api = runner.adapters[Platform.API_SERVER]
    webhook = runner.adapters[Platform.WEBHOOK]
    return bool(api._pending_agent_requests or api._inflight_agent_runs
                or any(not task.done() for task in api._active_run_tasks.values())
                or webhook._coalescer.pending or any(not t.done() for t in webhook._background_tasks))


def stamp_hold(runner):
    from cron.dispatch_hold import note_held, note_held_profiles
    from gateway.run import _cron_tick_profile_homes
    profiles = _cron_tick_profile_homes(runner.config)
    if profiles:
        note_held_profiles(profiles, strict=True)
    else:
        note_held(strict=True)


def release(runner):
    global _owner
    with _lock:
        _owner = None
    from gateway.drain_control import drain_requested
    if not drain_requested():
        runner._exit_external_drain()


def expire(runner):
    if held() and not _stopping and time.monotonic() >= _deadline:
        release(runner)


def command(runner, action, owner):
    global _owner, _deadline, _stopping
    from gateway.drain_control import drain_requested
    expire(runner)
    if _stopping or runner._draining or not runner._running:
        return 'refused' if action == 'commit' else 'stopping'
    if action == 'health':
        return 'unavailable' if held() or runner._external_drain_active or drain_requested() else 'ready'
    if action == 'begin' and not held():
        if runner._external_drain_active or drain_requested():
            return 'conflict'
        with _lock:
            _owner = owner
        _deadline = time.monotonic() + 30
        runner._enter_external_drain()
        stamp_hold(runner)
    if owner != _owner:
        return 'conflict'
    if action == 'release':
        release(runner)
        return 'released'
    if not runner._external_drain_active or drain_requested():
        return 'conflict'
    if action in ('poll', 'begin'):
        _deadline = time.monotonic() + 30
        return 'busy' if busy(runner) else 'quiet'
    if action == 'commit':
        stamp_hold(runner)
        if busy(runner):
            return 'refused'
        with _lock:
            if _active or time.monotonic() >= _deadline:
                return 'refused'
            os.kill(int(os.environ['KOSMI_SUPERVISOR_PID']), signal.SIGTERM)
            _stopping = True
        return 'stopping'
    return 'refused'


async def serve(runner):
    async def client(reader, writer):
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=3)
            action, owner = line.decode('ascii').split()
            result = command(runner, action, owner)
            writer.write((result + '\n').encode())
            await writer.drain()
        finally:
            writer.close()

    SOCKET.unlink(missing_ok=True)
    async with await asyncio.start_unix_server(client, path=SOCKET, start_serving=False) as server:
        SOCKET.chmod(0o600)
        await server.start_serving()
        while runner._running:
            expire(runner)
            await asyncio.sleep(1)
