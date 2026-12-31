import asyncio

import pytest

from app.ingest.ratelimit import RateLimiter

pytestmark = pytest.mark.anyio


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        assert seconds > 0
        self.now += seconds
        await asyncio.sleep(0)


def make(tpm: int, rpm: int) -> tuple[RateLimiter, FakeTime]:
    time = FakeTime()
    return RateLimiter(tpm, rpm, clock=time.clock, sleep=time.sleep), time


async def test_waits_for_tokens() -> None:
    limiter, time = make(tpm=100, rpm=10)
    await limiter.acquire(60)
    await limiter.acquire(40)
    assert time.now == 0
    await limiter.acquire(1)
    assert time.now == 60


async def test_waits_for_requests() -> None:
    limiter, time = make(tpm=100, rpm=3)
    await limiter.acquire(1, requests=3)
    await limiter.acquire(1)
    assert time.now == 60


async def test_window_slides() -> None:
    limiter, time = make(tpm=100, rpm=10)
    await limiter.acquire(50)
    time.now = 30
    await limiter.acquire(50)
    await limiter.acquire(50)
    assert time.now == 60  # only the first call has expired
    await limiter.acquire(50)
    assert time.now == 90


async def test_concurrent_callers_never_exceed_the_limit() -> None:
    limiter, time = make(tpm=100, rpm=100)
    finished: list[tuple[int, float]] = []

    async def caller(n: int) -> None:
        await limiter.acquire(50)
        finished.append((n, time.now))

    await asyncio.gather(*(caller(n) for n in range(6)))
    assert finished == [(0, 0), (1, 0), (2, 60), (3, 60), (4, 120), (5, 120)]


async def test_impossible_request_fails_instead_of_hanging() -> None:
    limiter, _ = make(tpm=100, rpm=10)
    with pytest.raises(ValueError):
        await limiter.acquire(101)
