"""Token bucket rate limiting.

How a token bucket works, per user:
- The user has a bucket holding up to CAPACITY tokens. It starts full.
- Each request takes one token. With no token left, the request is refused (HTTP 429)
  and the user is told how long to wait.
- Tokens flow back in at a steady REFILL rate (e.g. 0.5 per second = one every 2 seconds),
  up to CAPACITY.

So a user can ask a few questions quickly (a burst, up to CAPACITY), but cannot keep up a
high rate. This protects the LLM and Pinecone quotas (and their cost) from one user, a bug
in a client, or a script hammering the API.

Limits:
- Buckets live in this process's memory. With several API instances, each would have its
  own buckets; a shared store (Redis) would be needed then. Documented as a trade-off.
- Single event loop: take() has no "await" inside, so it cannot be interrupted halfway and
  needs no lock.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class TokenBucket:
    capacity: float
    refill_per_second: float
    tokens: float
    updated_at: float

    def refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.updated_at)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_second)
        self.updated_at = now

    def try_take(self, now: float, cost: float = 1.0) -> float:
        """Take tokens if available. Returns 0 if allowed, else the seconds to wait."""
        self.refill(now)
        if self.tokens >= cost:
            self.tokens -= cost
            return 0.0
        return (cost - self.tokens) / self.refill_per_second


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    remaining: int  # whole requests left right now
    retry_after_seconds: int  # 0 when allowed


class RateLimiter:
    """One token bucket per key (a user ID, or a client address for logins)."""

    # Above this many buckets, full ones are dropped: a full bucket is the same as no bucket.
    MAX_BUCKETS = 10_000

    def __init__(self, capacity: int, refill_per_second: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self.clock = clock  # tests pass a fake clock
        self.buckets: dict[str, TokenBucket] = {}

    def check(self, key: str) -> RateLimitDecision:
        now = self.clock()
        bucket = self.buckets.get(key)
        if bucket is None:
            self._make_room(now)
            bucket = self.buckets[key] = TokenBucket(self.capacity, self.refill_per_second, self.capacity, now)
        wait = bucket.try_take(now)
        if wait > 0:
            return RateLimitDecision(allowed=False, remaining=0, retry_after_seconds=max(1, math.ceil(wait)))
        return RateLimitDecision(allowed=True, remaining=int(bucket.tokens), retry_after_seconds=0)

    def _make_room(self, now: float) -> None:
        if len(self.buckets) < self.MAX_BUCKETS:
            return
        for key, bucket in list(self.buckets.items()):
            bucket.refill(now)
            if bucket.tokens >= bucket.capacity:
                del self.buckets[key]
