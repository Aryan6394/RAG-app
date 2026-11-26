"""
Rate limiter utility — enforces free-tier RPM limits with exponential back-off.
"""

import logging
import random
import time
from functools import wraps

logger = logging.getLogger(__name__)


def rate_limited(max_per_minute: int):
    """Decorator: enforce a maximum requests-per-minute with exponential back-off."""
    min_interval = 60.0 / max_per_minute
    last_called: list[float] = [0.0]

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            elapsed = time.monotonic() - last_called[0]
            wait = min_interval - elapsed
            if wait > 0:
                time.sleep(wait)
            retries = 0
            while True:
                try:
                    result = fn(*args, **kwargs)
                    last_called[0] = time.monotonic()
                    return result
                except Exception as exc:
                    if "429" in str(exc) and retries < 5:
                        backoff = (2 ** retries) + random.uniform(0, 1)
                        logger.warning("Rate limited. Retrying in %.1fs (attempt %d)…", backoff, retries + 1)
                        time.sleep(backoff)
                        retries += 1
                    else:
                        raise
        return wrapper
    return decorator

