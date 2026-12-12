from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any


class EventBus:
    """Small in-process pub/sub bus used by tests and the local API runtime."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._subscriber_loops: dict[asyncio.Queue[dict[str, Any]], asyncio.AbstractEventLoop] = {}
        self.history: list[dict[str, Any]] = []

    async def publish(self, event: dict[str, Any]) -> None:
        self.history.append(event)
        stale: list[asyncio.Queue[dict[str, Any]]] = []
        for queue in self._subscribers:
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                stale.append(queue)
        for queue in stale:
            self._subscribers.discard(queue)
            self._subscriber_loops.pop(queue, None)

    def publish_from_thread(self, event: dict[str, Any]) -> None:
        self.history.append(event)
        stale: list[asyncio.Queue[dict[str, Any]]] = []
        for queue in list(self._subscribers):
            loop = self._subscriber_loops.get(queue)
            if loop is None or loop.is_closed():
                stale.append(queue)
                continue
            loop.call_soon_threadsafe(self._put_nowait, queue, event)
        for queue in stale:
            self._subscribers.discard(queue)
            self._subscriber_loops.pop(queue, None)

    def clear_history(self) -> None:
        self.history.clear()

    def _put_nowait(self, queue: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            self._subscribers.discard(queue)
            self._subscriber_loops.pop(queue, None)

    async def subscribe(self) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        self._subscriber_loops[queue] = asyncio.get_running_loop()
        self._subscribers.add(queue)
        try:
            for event in self.history[-20:]:
                yield event
            while True:
                yield await queue.get()
        finally:
            self._subscribers.discard(queue)
            self._subscriber_loops.pop(queue, None)
