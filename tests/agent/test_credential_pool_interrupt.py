"""Regression test for #26145: credential pool rotation after interrupt-resume.

When has_retried_429 is lost (user cancels between 429s), the pool should
still rotate if the current credential is already marked exhausted.
"""
from unittest.mock import MagicMock, patch

import pytest

from agent.credential_pool import PooledCredential, STATUS_EXHAUSTED
from agent.error_classifier import FailoverReason


def _make_entry(idx, **overrides):
    defaults = dict(
        provider="test-provider",
        id=f"cred-{idx}",
        label=f"Credential {idx}",
        auth_type="api_key",
        priority=idx,
        source="manual",
        access_token=f"key-{idx}",
    )
    defaults.update(overrides)
    return PooledCredential(**defaults)


def _make_pool(entries):
    pool = MagicMock()
    pool.entries = MagicMock(return_value=entries)
    pool.current.return_value = entries[0]
    # Must be set explicitly — MagicMock.provider returns a truthy
    # child mock, which would trigger the provider-mismatch guard.
    pool.provider = ""
    return pool


def test_rotate_immediately_when_credential_already_exhausted():
    """If current credential has last_status='exhausted', rotate on first 429
    instead of retrying (Option A fix for #26145)."""
    entries = [_make_entry(0, last_status=STATUS_EXHAUSTED, last_error_code=429), _make_entry(1)]
    pool = _make_pool(entries)
    pool.mark_exhausted_and_rotate.return_value = entries[1]

    from run_agent import AIAgent
    with patch("model_tools.get_tool_definitions", return_value=[]),          patch("model_tools.check_toolset_requirements", return_value={}),          patch("agent.process_bootstrap.OpenAI"):
        agent = MagicMock(spec=AIAgent)
        agent._credential_pool = pool
        agent._swap_credential = MagicMock()
        recovered, retried = AIAgent._recover_with_credential_pool(
            agent,
            status_code=429,
            has_retried_429=False,  # Key: False on first 429 after interrupt
            classified_reason=FailoverReason.rate_limit,
        )

    assert recovered is True
    assert retried is False
    pool.mark_exhausted_and_rotate.assert_called_once()
    agent._swap_credential.assert_called_once_with(entries[1])


def test_anthropic_generic_429_rotates_before_backoff_after_interrupt(monkeypatch):
    from types import SimpleNamespace

    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import CredentialPool
    from agent.turn_retry_state import TurnRetryState

    base = "https://api.anthropic.com"
    model = "claude-opus-5-5"
    failed = _make_entry(0, provider="anthropic", base_url=base)
    wrong_endpoint = _make_entry(1, provider="anthropic", base_url="https://other.example")
    backup = _make_entry(2, provider="anthropic", base_url=base)
    pool = CredentialPool("anthropic", [failed, wrong_endpoint, backup])
    monkeypatch.setattr(pool, "_persist", MagicMock())
    agent = SimpleNamespace(
        _credential_pool=pool, provider="anthropic", base_url=base, model=model,
        api_key=failed.access_token, _credential_pool_entry_id=failed.id, _swap_credential=MagicMock(),
    )

    # An interrupted previous turn leaves the next turn with no 429 retry recorded.
    recovered, retried = recover_with_credential_pool(
        agent, status_code=429, has_retried_429=TurnRetryState().has_retried_429,
        error_context={"reason": "rate_limit_error",
                       "message": "This request would exceed your account's rate limit."},
    )

    assert recovered and not retried
    assert agent._swap_credential.call_args.args[0].id == backup.id
    assert pool.next_available_at(model=model) is None


def test_anthropic_single_credential_preserves_first_retry(monkeypatch):
    from types import SimpleNamespace

    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import CredentialPool

    base = "https://api.anthropic.com"
    entry = _make_entry(0, provider="anthropic", base_url=base)
    pool = CredentialPool("anthropic", [entry])
    persist = MagicMock()
    monkeypatch.setattr(pool, "_persist", persist)
    agent = SimpleNamespace(
        _credential_pool=pool, provider="anthropic", base_url=base, model="claude-opus-5-5",
        api_key=entry.access_token, _credential_pool_entry_id=entry.id, _swap_credential=MagicMock(),
    )
    assert recover_with_credential_pool(agent, status_code=429, has_retried_429=False) == (False, True)
    assert pool.next_available_at(model=agent.model) is None
    persist.assert_not_called()
    agent._swap_credential.assert_not_called()


@pytest.mark.parametrize("utilization, use_weekly_reset", [(100, True), (1.0, False)])
def test_anthropic_oauth_rotation_persists_reset(monkeypatch, utilization, use_weekly_reset):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import CredentialPool

    base = "https://api.anthropic.com"
    model = "claude-opus-5-5"
    now = datetime.now(timezone.utc)
    weekly = now + timedelta(days=2)
    response_reset = now + timedelta(hours=1)
    failed = _make_entry(0, provider="anthropic", base_url=base, auth_type="oauth",
                         access_token="sk-ant-oat01-synthetic-test-token")
    backup = _make_entry(1, provider="anthropic", base_url=base)
    pool = CredentialPool("anthropic", [failed, backup])
    persisted = []
    monkeypatch.setattr(pool, "_persist", lambda: persisted.append(pool._entries[0].model_cooldowns[model]))

    def usage(url, headers, *, timeout):
        assert headers["Authorization"] == f"Bearer {failed.access_token}"
        return {
            "seven_day": {"utilization": utilization, "resets_at": weekly.isoformat()},
            "seven_day_sonnet": {"utilization": 100, "resets_at": (weekly + timedelta(days=1)).isoformat()},
        }

    monkeypatch.setattr("agent.account_usage._get_json", usage)
    agent = SimpleNamespace(
        _credential_pool=pool, provider="anthropic", base_url=base, model=model,
        api_key=failed.access_token, _credential_pool_entry_id=failed.id, _swap_credential=MagicMock(),
    )

    assert recover_with_credential_pool(
        agent, status_code=429, has_retried_429=False,
        error_context={"reset_at": response_reset.isoformat()},
    ) == (True, False)
    assert persisted == [(weekly if use_weekly_reset else response_reset).timestamp()]
