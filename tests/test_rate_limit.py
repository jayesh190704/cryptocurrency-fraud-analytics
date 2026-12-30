from app.utils.rate_limit import MutationRateLimiter


def test_mutation_limiter_enforces_window_limit():
    limiter = MutationRateLimiter(limit=1, window_seconds=60)

    assert limiter.allow("client:endpoint") is True
    assert limiter.allow("client:endpoint") is False


def test_mutation_limiter_bounds_tracked_keys():
    limiter = MutationRateLimiter(limit=2, window_seconds=60, max_keys=1)

    assert limiter.allow("first:endpoint") is True
    assert limiter.allow("second:endpoint") is True
    assert len(limiter._events) == 1
    assert "second:endpoint" in limiter._events
