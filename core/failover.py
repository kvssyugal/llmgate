# core/failover.py
# -----------------
# The health checker and failover system.
#
# Two jobs:
# 1. HEALTH CHECKER: every 30 seconds, ping every model and update its status
# 2. FAILOVER: if a request fails mid-flight, automatically retry with another model
#
# This is what makes LLMGate "reliable" — models can go down and users won't notice.

import asyncio
import logging
import time
from typing import Optional

from config.settings import settings

logger = logging.getLogger(__name__)


class HealthChecker:
    """
    Runs in the background and continuously checks if all models are alive.

    How it works:
    - When LLMGate starts, this starts running in the background
    - Every N seconds (default: 30), it pings each model's health endpoint
    - It updates adapter.is_available = True/False based on the result
    - The router reads adapter.is_available when deciding which model to use

    So if Ollama crashes at 2pm, by 2:00:30 the router already knows
    and will stop sending requests to it.
    """

    def __init__(self, adapters: dict, interval: int = None):
        """
        adapters: { model_name: AdapterInstance }
        interval: how many seconds between health checks
        """
        self.adapters = adapters
        self.interval = interval or settings.health_check_interval
        self._running = False
        self._task = None   # The background asyncio task

    async def start(self):
        """Start the background health check loop."""
        self._running = True
        logger.info(f"Health checker started (interval: {self.interval}s)")

        # Run all health checks immediately on startup
        await self._run_checks()

        # Then keep running in the background
        self._task = asyncio.create_task(self._loop())

    async def stop(self):
        """Stop the background health check loop gracefully."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Health checker stopped")

    async def _loop(self):
        """The infinite loop that runs health checks every N seconds."""
        while self._running:
            await asyncio.sleep(self.interval)
            await self._run_checks()

    async def _run_checks(self):
        """
        Run health checks on all adapters simultaneously.
        We use asyncio.gather() to check them all at the same time
        instead of one by one (faster).
        """
        logger.debug("Running health checks on all models...")

        # Check all models at the same time (parallel)
        results = await asyncio.gather(
            *[self._check_one(name, adapter)
              for name, adapter in self.adapters.items()],
            return_exceptions=True   # Don't crash if one check fails
        )

        # Log a summary
        healthy = sum(1 for r in results if r is True)
        total = len(self.adapters)
        logger.info(f"Health check complete: {healthy}/{total} models healthy")

    async def _check_one(self, name: str, adapter) -> bool:
        """Check a single adapter and log the result."""
        try:
            is_healthy = await adapter.health_check()
            status = "✓ healthy" if is_healthy else "✗ unavailable"
            logger.info(f"  {name}: {status}")
            return is_healthy
        except Exception as e:
            logger.warning(f"  {name}: ✗ error during health check — {e}")
            adapter.is_available = False
            return False


class FailoverHandler:
    """
    Handles automatic retry/failover when a request fails.

    If model A fails to respond → try model B → try model C → give up with error.
    The user never sees the failed attempt — they just get a response from model B.
    """

    def __init__(self, adapters: dict, max_retries: int = 2):
        self.adapters = adapters
        self.max_retries = max_retries  # How many different models to try

    async def execute_with_failover(
        self,
        primary_model: str,
        message: str,
        system_prompt: Optional[str] = None
    ) -> tuple[str, str]:
        """
        Try to get a response, with automatic failover on failure.

        Returns: (reply_text, model_name_that_succeeded)
        Raises: RuntimeError if ALL models fail
        """

        # Build the list of models to try: primary first, then others
        models_to_try = self._get_fallback_order(primary_model)
        last_error = None

        for model_name in models_to_try:
            adapter = self.adapters.get(model_name)
            if not adapter or not adapter.is_available:
                continue    # Skip models that are known to be down

            try:
                logger.info(f"Attempting request with model: {model_name}")
                start = time.time()

                reply = await adapter.chat(message, system_prompt)

                elapsed = int((time.time() - start) * 1000)
                logger.info(f"Success with {model_name} in {elapsed}ms")
                return reply, model_name

            except Exception as e:
                logger.warning(f"Model {model_name} failed: {e}. Trying next...")
                adapter.is_available = False    # Mark as down immediately
                last_error = e
                continue

        # All models failed
        raise RuntimeError(
            f"All models failed. Last error: {last_error}. "
            f"Tried: {models_to_try}"
        )

    def _get_fallback_order(self, primary_model: str) -> list:
        """
        Returns the order in which to try models.
        Primary model goes first, then all other healthy models.
        """
        all_models = list(self.adapters.keys())

        # Put primary first
        order = [primary_model]

        # Add remaining healthy models as fallbacks
        for name in all_models:
            if name != primary_model:
                order.append(name)

        return order[:self.max_retries + 1]   # Limit total attempts
