"""SSE response plumbing: connection headers and guaranteed release of a concurrency permit."""

from __future__ import annotations

import threading
from typing import Callable

from anyio import to_thread
from starlette.responses import StreamingResponse

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no",  # nginx: do not buffer the stream
    "Connection": "keep-alive",
}


class Lease:
    """A held gate permit that can be released from any thread, exactly once."""

    def __init__(self, manager):
        self._manager, self._done, self._lock = manager, False, threading.Lock()

    @classmethod
    async def acquire(cls, gate) -> "Lease":
        manager = gate.slot()  # blocking acquire (up to wait_timeout) must not run on the event loop
        await to_thread.run_sync(manager.__enter__)
        return cls(manager)

    def release(self) -> None:
        with self._lock:
            if self._done:
                return
            self._done = True
        self._manager.__exit__(None, None, None)


class SSEResponse(StreamingResponse):
    """StreamingResponse that always runs ``on_close`` and closes the generator.

    Depending on the ASGI server a client disconnect either cancels the stream task or only makes
    the next ``send`` fail; in the second case an idle generator would never be finalised. Doing it
    here makes permit release deterministic, including when the generator never started.
    """

    def __init__(self, content, on_close: Callable[[], None], **kwargs):
        super().__init__(content, media_type="text/event-stream", headers=SSE_HEADERS, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self.body_iterator.aclose()
            finally:
                self._on_close()
