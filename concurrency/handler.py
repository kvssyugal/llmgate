# queue/handler.py
# ----------------
# The concurrency handler.
# This solves Problem #1: "Only one request at a time."
#
# How it works:
# We use a "semaphore" — think of it as a bouncer at a club.
# The club has 10 spots. If 10 people are inside, the bouncer makes
# the 11th person wait at the door until someone leaves.
# Once someone leaves → the next person can come in.
#
# This means we handle up to N requests simultaneously,
# and the rest wait in line instead of crashing.

import asyncio
import logging
import time
from typing import Callable, Any

from config.settings import settings

logger = logging.getLogger(__name__)


class ConcurrencyHandler:
    """
    Controls how many requests we process at the same time.
    Prevents overloading the models when too many requests arrive at once.
    """

    def __init__(self, max_concurrent: int = None):
        max_concurrent = max_concurrent or settings.max_concurrent_requests
        # asyncio.Semaphore is Python's built-in concurrency limiter
        # It allows exactly `max_concurrent` operations at the same time
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self.max_concurrent = max_concurrent
        self._active_count = 0      # Track how many requests are active right now
        self._total_handled = 0     # Track total requests handled (for stats)

        logger.info(f"Concurrency handler ready (max: {max_concurrent} simultaneous)")

    async def run(self, func: Callable, *args, **kwargs) -> Any:
        """
        Run a function with concurrency control.

        Usage:
            result = await handler.run(adapter.chat, message="hello")

        What happens:
        - If fewer than max_concurrent tasks are running → runs immediately
        - If at max capacity → waits until a slot opens up
        - Either way, the caller gets their result when ready
        """

        # "async with self._semaphore" is the magic:
        # - Acquires a slot (or waits for one)
        # - Runs the function
        # - Releases the slot automatically when done

        wait_start = time.time()

        async with self._semaphore:
            wait_time = int((time.time() - wait_start) * 1000)
            if wait_time > 100:  # Only log if we actually had to wait
                logger.info(f"Request waited {wait_time}ms for a slot")

            self._active_count += 1
            self._total_handled += 1

            try:
                logger.debug(
                    f"Running request "
                    f"(active: {self._active_count}/{self.max_concurrent})"
                )
                result = await func(*args, **kwargs)
                return result
            finally:
                # This ALWAYS runs, even if an exception occurs
                # Ensures we always release the slot
                self._active_count -= 1

    @property
    def stats(self) -> dict:
        """Return current usage statistics."""
        return {
            "active_requests": self._active_count,
            "max_concurrent": self.max_concurrent,
            "total_handled": self._total_handled,
            "slots_available": self.max_concurrent - self._active_count
        }
