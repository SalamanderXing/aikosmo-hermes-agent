"""An admitted API message with an image never reads the transcript, and a refused one leaves no file behind.

Its own row holds the image. Reading the whole transcript for other owners outlasted the Cloud backend's 20 s on
Kosmi's store: the customer was told to send again and every copy ran (17 replies to three messages, 2026-12-16)."""
import base64
from pathlib import Path

import pytest

from gateway.session_api_turn import admit_api_turn
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority import _admission_media

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def _picture(text):
    return [{"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG).decode()}}]


@pytest.fixture
def scans(monkeypatch):
    calls, scan = [], _admission_media.history_mentions

    def recorded(holder, references):
        calls.append([reference["path"] for reference in references])
        return scan(holder, references)

    monkeypatch.setattr(_admission_media, "history_mentions", recorded)
    return calls


def _admit(api, request_id, text="What is wrong here?"):
    return admit_api_turn(api, session_id="chat", request_id=request_id, user_message=_picture(text), conversation_history=[])


def test_an_admitted_image_is_kept_without_reading_the_transcript(api, owner, monkeypatch, scans):
    monkeypatch.setattr(owner, "_schedule", lambda ref: None)
    for request_id in ("first", "second", "second"):  # the last one is an exact retry
        _authority, _ref, row = _admit(api, request_id)
        (reference,) = row["payload"]["api_turn_v1"]["media"]
        assert Path(reference["path"]).read_bytes() == PNG
    assert scans == []


def test_a_refused_image_is_still_collected(api, owner, monkeypatch, scans):
    monkeypatch.setattr(owner, "_schedule", lambda ref: None)
    _admit(api, "taken")
    with pytest.raises(AuthorityRefusal):
        _admit(api, "taken", "another text under the same key")
    other = PNG + b"\0"
    refused = _picture("another picture under the same key")
    refused[1]["image_url"]["url"] = "data:image/png;base64," + base64.b64encode(other).decode()
    with pytest.raises(AuthorityRefusal):
        admit_api_turn(api, session_id="chat", request_id="taken", user_message=refused, conversation_history=[])
    assert scans and not Path(scans[-1][0]).exists()
