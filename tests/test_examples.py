"""The examples start and handle a webhook end to end, against a mocked Photon API and a scripted model."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import respx
from fastapi.testclient import TestClient
from support import (
    API_KEY,
    BASE_URL,
    LINE,
    PROJECT,
    SPACE,
    WEBHOOK_SECRET,
    api_url,
    body_of,
    event_json,
    message_json,
    scripted,
    signed,
)

EXAMPLES = Path(__file__).parent.parent / "examples"


def load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def example_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name, value in {
        "PHOTON_PROJECT_ID": PROJECT,
        "PHOTON_API_KEY": API_KEY,
        "PHOTON_API_URL": BASE_URL,
        "PHOTON_AGENT_USER_ID": LINE,
        "PHOTON_WEBHOOK_SECRET": WEBHOOK_SECRET,
        "MODEL": "test",
        "DATABASE": str(tmp_path / "app.db"),
        "ATTACHMENT_DIR": str(tmp_path / "files"),
    }.items():
        monkeypatch.setenv(name, value)


def test_outreach_example_imports(example_env: None) -> None:
    assert load(EXAMPLES / "outreach_approval.py").main


def test_webhook_example_answers_and_approves(example_env: None, photon: respx.MockRouter) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    app_module = load(EXAMPLES / "webhook_resumption" / "app.py")
    other = ("send_message", {"space_id": "pho_spc_other", "text": "running late"})
    with app_module.agent.override(model=scripted(other)), TestClient(app_module.app) as http:
        body = body_of(event_json("tell bob I'm late"))
        assert http.post("/webhooks/photon", content=body, headers={"webhook-id": "evt_1"}).status_code == 401
        assert http.post("/webhooks/photon", content=body, headers=signed(body)).status_code == 204
        pending: list[Any] = []
        for _ in range(300):
            pending = http.get(f"/approvals/{SPACE}").json()
            if pending:
                break
            time.sleep(0.02)
        assert pending[0]["args"]["text"] == "running late"
        decided = http.post(
            f"/approvals/{SPACE}", json={pending[0]["tool_call_id"]: {"action": "approve", "text": "late!"}}
        )
        assert decided.status_code == 200
        assert http.get(f"/approvals/{SPACE}").json() == []
        assert http.post(f"/approvals/{SPACE}", json={"x": {"action": "approve"}}).status_code == 404
    sent = [json.loads(call.request.content) for call in send.calls]
    assert [(m["spaceId"], m["content"]["text"]) for m in sent] == [("pho_spc_other", "late!"), (SPACE, "done")]
