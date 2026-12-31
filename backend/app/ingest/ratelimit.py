"""Client-side limit on Gemini usage, shared by everything in one process."""

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable

WINDOW_SECONDS = 60.0


class RateLimiter:
    """Allow at most `tpm` tokens and `rpm` requests in any 60 seconds, first come first served."""

    def __init__(
        self,
        tpm: int,
        rpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.tpm = tpm
        self.rpm = rpm
        self._clock = clock
        self._sleep = sleep
        self._used: deque[tuple[float, int, int]] = deque()  # time, tokens, requests
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: int, requests: int = 1) -> None:
        """Wait until this much usage fits, then record it."""
        if tokens > self.tpm or requests > self.rpm:
            raise ValueError("This batch is larger than the whole per-minute limit.")
        async with self._lock:  # held while waiting, so callers keep their order
            while True:
                now = self._clock()
                while self._used and self._used[0][0] + WINDOW_SECONDS <= now:
                    self._used.popleft()
                if (
                    sum(used[1] for used in self._used) + tokens <= self.tpm
                    and sum(used[2] for used in self._used) + requests <= self.rpm
                ):
                    self._used.append((now, tokens, requests))
                    return
                await self._sleep(self._used[0][0] + WINDOW_SECONDS - now)
