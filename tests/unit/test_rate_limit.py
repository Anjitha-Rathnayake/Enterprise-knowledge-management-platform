"""Tests for the token bucket rate limiter, with a fake clock so no test has to wait."""

from app.core.rate_limit import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_limiter(capacity: int = 3, refill: float = 0.5) -> tuple[RateLimiter, FakeClock]:
    clock = FakeClock()
    return RateLimiter(capacity, refill, clock=clock), clock


def test_allows_a_burst_up_to_capacity_then_refuses():
    limiter, _ = make_limiter(capacity=3)

    decisions = [limiter.check("u1") for _ in range(4)]

    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert [d.remaining for d in decisions[:3]] == [2, 1, 0]


def test_refused_request_says_how_long_to_wait():
    limiter, _ = make_limiter(capacity=1, refill=0.5)  # one token every 2 seconds
    limiter.check("u1")

    decision = limiter.check("u1")

    assert not decision.allowed
    assert decision.retry_after_seconds == 2


def test_tokens_flow_back_over_time():
    limiter, clock = make_limiter(capacity=2, refill=0.5)
    limiter.check("u1")
    limiter.check("u1")
    assert not limiter.check("u1").allowed

    clock.advance(2.0)  # one token back
    assert limiter.check("u1").allowed
    assert not limiter.check("u1").allowed


def test_bucket_never_fills_above_capacity():
    limiter, clock = make_limiter(capacity=2, refill=1.0)
    limiter.check("u1")

    clock.advance(3600)

    assert [limiter.check("u1").allowed for _ in range(3)] == [True, True, False]


def test_each_key_has_its_own_bucket():
    limiter, _ = make_limiter(capacity=1)
    limiter.check("u1")

    assert not limiter.check("u1").allowed
    assert limiter.check("u2").allowed


def test_full_idle_buckets_are_dropped_when_too_many(monkeypatch):
    limiter, clock = make_limiter(capacity=1, refill=1.0)
    monkeypatch.setattr(RateLimiter, "MAX_BUCKETS", 3)
    for user in ("a", "b", "c"):
        limiter.check(user)

    clock.advance(10)  # all three buckets are full again
    limiter.check("d")

    assert set(limiter.buckets) == {"d"}
