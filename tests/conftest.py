"""Shared fixtures: no developer environment leaks in, and HTTP is mocked at the network boundary."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import pytest
import respx
from support import API_KEY, BASE_URL, PROJECT

from pydantic_ai_photon import PhotonClient

PHOTON_ENVIRONMENT = (
    "PHOTON_PROJECT_ID",
    "PHOTON_API_KEY",
    "PHOTON_API_URL",
    "PHOTON_AGENT_USER_ID",
    "PHOTON_WEBHOOK_SECRET",
)

ClientFactory = Callable[..., PhotonClient]

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in PHOTON_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def photon_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHOTON_PROJECT_ID", PROJECT)
    monkeypatch.setenv("PHOTON_API_KEY", API_KEY)
    monkeypatch.setenv("PHOTON_API_URL", BASE_URL)


@pytest.fixture
def photon() -> Iterator[respx.MockRouter]:
    """Every HTTP request httpx makes. Unrouted requests fail."""
    with respx.mock(assert_all_called=False) as router:
        yield router


@pytest.fixture
async def make_client() -> AsyncIterator[ClientFactory]:
    clients: list[PhotonClient] = []

    def make(**overrides: Any) -> PhotonClient:
        options: dict[str, Any] = {"project_id": PROJECT, "api_key": API_KEY, "base_url": BASE_URL, **overrides}
        client = PhotonClient(options.pop("project_id"), **options)
        clients.append(client)
        return client

    yield make
    for client in clients:
        await client.aclose()


@pytest.fixture
def client(make_client: ClientFactory) -> PhotonClient:
    return make_client()
