# memory/manager.py
# -----------------
# The memory manager watches RAM and GPU memory usage.
# It has two jobs:
#
# 1. MONITOR — track how much memory is being used right now
# 2. WARN / ACT — if memory gets dangerously high, log a warning
#    and optionally trigger cleanup (restart a model, free cache, etc.)
#
# Why this matters:
# vLLM and Ollama slowly eat more and more memory over time.
# Without monitoring, the server silently runs out of memory and crashes.
# With this manager, we can see it coming and act before it's too late.

import asyncio
import logging
import psutil          # Cross-platform RAM monitoring (CPU memory)
import os
from dataclasses import dataclass
from typing import Optional, Callable

logger = logging.getLogger(__name__)


@dataclass
class MemorySnapshot:
    """
    A snapshot of memory usage at one point in time.
    Like a photo of how much memory is being used right now.
    """
    # RAM (normal computer memory, not GPU)
    ram_total_gb: float         # Total RAM on the machine
    ram_used_gb: float          # How much is currently used
    ram_free_gb: float          # How much is free
    ram_percent: float          # % used (e.g. 78.5)

    # GPU memory (if available)
    gpu_total_gb: Optional[float] = None    # Total GPU VRAM
    gpu_used_gb: Optional[float] = None     # How much GPU memory is used
    gpu_free_gb: Optional[float] = None     # How much GPU memory is free
    gpu_percent: Optional[float] = None     # % of GPU memory used

    # Status
    status: str = "ok"          # "ok", "warning", "critical"

    def __str__(self):
        ram = f"RAM: {self.ram_used_gb:.1f}/{self.ram_total_gb:.1f}GB ({self.ram_percent:.0f}%)"
        if self.gpu_total_gb:
            gpu = f" | GPU: {self.gpu_used_gb:.1f}/{self.gpu_total_gb:.1f}GB ({self.gpu_percent:.0f}%)"
        else:
            gpu = " | GPU: not available"
        return f"{ram}{gpu} [{self.status.upper()}]"


class MemoryManager:
    """
    Monitors memory usage and alerts when things get dangerous.

    Thresholds:
    - WARNING  at 75% — log a warning, things are getting tight
    - CRITICAL at 90% — log an error, trigger cleanup callback if set

    Works for both RAM and GPU memory.
    """

    def __init__(
        self,
        warning_threshold: float = 75.0,    # % — warn above this
        critical_threshold: float = 90.0,   # % — act above this
        check_interval: int = 60,           # seconds between checks
        on_critical: Optional[Callable] = None  # function to call in emergency
    ):
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.check_interval = check_interval
        self.on_critical = on_critical      # Optional callback for critical state

        self._running = False
        self._task = None
        self._last_snapshot: Optional[MemorySnapshot] = None

        # Try to import GPU monitoring (only works if pynvml is installed)
        self._gpu_available = self._init_gpu()

    def _init_gpu(self) -> bool:
        """
        Try to set up GPU monitoring via pynvml (NVIDIA Management Library).
        Returns True if GPU monitoring is available, False if not.
        On Mac or machines without NVIDIA GPU, this will return False — that's fine.
        """
        try:
            import pynvml
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            logger.info(f"GPU monitoring enabled — {count} GPU(s) detected")
            return True
        except Exception:
            logger.info("GPU monitoring not available (no NVIDIA GPU or pynvml not installed)")
            return False

    def get_snapshot(self) -> MemorySnapshot:
        """
        Take a snapshot of current memory usage right now.
        This is instant — reads current system stats.
        """
        # --- RAM stats (always available) ---
        ram = psutil.virtual_memory()
        ram_total = ram.total / (1024 ** 3)     # Convert bytes → GB
        ram_used = ram.used / (1024 ** 3)
        ram_free = ram.available / (1024 ** 3)
        ram_percent = ram.percent

        snapshot = MemorySnapshot(
            ram_total_gb=round(ram_total, 2),
            ram_used_gb=round(ram_used, 2),
            ram_free_gb=round(ram_free, 2),
            ram_percent=round(ram_percent, 1),
        )

        # --- GPU stats (only if NVIDIA GPU available) ---
        if self._gpu_available:
            try:
                import pynvml
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)   # First GPU
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)

                gpu_total = mem.total / (1024 ** 3)
                gpu_used = mem.used / (1024 ** 3)
                gpu_free = mem.free / (1024 ** 3)
                gpu_percent = (mem.used / mem.total) * 100

                snapshot.gpu_total_gb = round(gpu_total, 2)
                snapshot.gpu_used_gb = round(gpu_used, 2)
                snapshot.gpu_free_gb = round(gpu_free, 2)
                snapshot.gpu_percent = round(gpu_percent, 1)
            except Exception as e:
                logger.warning(f"Could not read GPU memory: {e}")

        # --- Determine status ---
        # Check both RAM and GPU (if available) against thresholds
        worst_percent = ram_percent
        if snapshot.gpu_percent is not None:
            worst_percent = max(worst_percent, snapshot.gpu_percent)

        if worst_percent >= self.critical_threshold:
            snapshot.status = "critical"
        elif worst_percent >= self.warning_threshold:
            snapshot.status = "warning"
        else:
            snapshot.status = "ok"

        self._last_snapshot = snapshot
        return snapshot

    async def start(self):
        """Start the background memory monitoring loop."""
        self._running = True
        logger.info(
            f"Memory manager started "
            f"(warn: {self.warning_threshold}%, critical: {self.critical_threshold}%, "
            f"interval: {self.check_interval}s)"
        )
        # Take an immediate snapshot on startup
        snapshot = self.get_snapshot()
        logger.info(f"Initial memory: {snapshot}")

        # Start the background loop
        self._task = asyncio.create_task(self._loop())

    async def stop(self):
        """Stop the background monitoring loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Memory manager stopped")

    async def _loop(self):
        """The background loop that checks memory every N seconds."""
        while self._running:
            await asyncio.sleep(self.check_interval)
            await self._check()

    async def _check(self):
        """Take a snapshot and react based on the status."""
        snapshot = self.get_snapshot()

        if snapshot.status == "critical":
            logger.error(f"CRITICAL memory usage! {snapshot}")
            # If a callback was provided, call it (e.g. restart a model)
            if self.on_critical:
                try:
                    await self.on_critical(snapshot)
                except Exception as e:
                    logger.error(f"Critical callback failed: {e}")

        elif snapshot.status == "warning":
            logger.warning(f"High memory usage: {snapshot}")

        else:
            logger.debug(f"Memory OK: {snapshot}")

    @property
    def current(self) -> Optional[MemorySnapshot]:
        """Return the most recent snapshot without doing a new check."""
        return self._last_snapshot

    def report(self) -> dict:
        """Return memory stats as a dictionary (for the /stats API endpoint)."""
        snapshot = self.get_snapshot()
        result = {
            "ram": {
                "total_gb": snapshot.ram_total_gb,
                "used_gb": snapshot.ram_used_gb,
                "free_gb": snapshot.ram_free_gb,
                "percent": snapshot.ram_percent,
            },
            "status": snapshot.status
        }
        if snapshot.gpu_total_gb is not None:
            result["gpu"] = {
                "total_gb": snapshot.gpu_total_gb,
                "used_gb": snapshot.gpu_used_gb,
                "free_gb": snapshot.gpu_free_gb,
                "percent": snapshot.gpu_percent,
            }
        else:
            result["gpu"] = "not available"
        return result
