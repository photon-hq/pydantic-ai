"""The table of webhook events InboundProcessor has accepted: one row per event ID, pending until handled.

A redelivered event finds its row and is skipped. Rows still pending when the process starts were
left by a crash and are handled again. The ``space_id`` column holds the conversation key: the space ID,
or ``space_id:thread_id`` for a Slack thread.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS photon_events (
        event_id TEXT PRIMARY KEY,
        space_id TEXT NOT NULL,
        payload TEXT NOT NULL,
        status TEXT NOT NULL,
        received_at REAL NOT NULL,
        finished_at REAL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_photon_events_space_status_received
        ON photon_events (space_id, status, received_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_photon_events_pending_received
        ON photon_events (received_at) WHERE status = 'pending'
    """,
)


class EventLog:
    def __init__(self, database: str | Path) -> None:
        self._database = Path(database)
        self._lock = threading.Lock()
        self._ready = False

    @contextmanager
    def _connected(self) -> Generator[sqlite3.Connection]:
        if str(self._database) != ":memory:":
            self._database.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._database, timeout=30)
        try:
            with connection:
                if not self._ready:
                    for statement in _SCHEMA:
                        connection.execute(statement)
                    self._ready = True
                yield connection
        finally:
            connection.close()

    async def _run(self, work: Callable[[sqlite3.Connection], T]) -> T:
        def run() -> T:
            with self._lock, self._connected() as connection:
                return work(connection)

        return await asyncio.to_thread(run)

    async def record(self, event_id: str, space_id: str, payload: dict[str, Any]) -> bool:
        """Store a new event as pending. False if the event ID was already stored."""

        def insert(connection: sqlite3.Connection) -> bool:
            cursor = connection.execute(
                "INSERT OR IGNORE INTO photon_events (event_id, space_id, payload, status, received_at) "
                "VALUES (?, ?, ?, 'pending', ?)",
                (event_id, space_id, json.dumps(payload), time.time()),
            )
            return cursor.rowcount == 1

        return await self._run(insert)

    async def finish(self, event_ids: list[str]) -> None:
        def update(connection: sqlite3.Connection) -> None:
            connection.executemany(
                "UPDATE photon_events SET status = 'done', finished_at = ? WHERE event_id = ?",
                [(time.time(), event_id) for event_id in event_ids],
            )

        await self._run(update)

    async def pending(self) -> list[dict[str, Any]]:
        """The payloads of unfinished events, oldest first."""

        def select(connection: sqlite3.Connection) -> list[dict[str, Any]]:
            rows = connection.execute(
                "SELECT payload FROM photon_events WHERE status = 'pending' ORDER BY received_at, rowid"
            ).fetchall()
            return [json.loads(row[0]) for row in rows]

        return await self._run(select)

    async def latest_for_space(self, space_id: str) -> dict[str, Any] | None:
        """The payload of the most recent completed event for ``space_id``, if any."""

        def select(connection: sqlite3.Connection) -> dict[str, Any] | None:
            row = connection.execute(
                "SELECT payload FROM photon_events "
                "WHERE space_id = ? AND status = 'done' ORDER BY received_at DESC, rowid DESC LIMIT 1",
                (space_id,),
            ).fetchone()
            return json.loads(row[0]) if row is not None else None

        return await self._run(select)
