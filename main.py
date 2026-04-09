# main.py
# -------
# The entry point of LLMGate.
# This file starts the server, wires everything together,
# and manages startup/shutdown.
#
# Run with:  uvicorn main:app --reload --port 8000

import logging
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
import os

from config.settings import settings, MODEL_REGISTRY
from adapters.ollama import OllamaAdapter
from adapters.vllm import VLLMAdapter
from core.router import Router
from core.failover import HealthChecker, FailoverHandler
from concurrency.handler import ConcurrencyHandler
from memory.manager import MemoryManager
from api.routes import router as api_router

# Set up logging — this prints readable logs to the terminal
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# STARTUP & SHUTDOWN
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    This runs code BEFORE the server starts accepting requests (startup)
    and AFTER it stops (shutdown).

    Startup: create adapters, start health checker
    Shutdown: stop health checker, close connections
    """

    # ── STARTUP ──────────────────────────────
    logger.info(f"Starting {settings.app_name} v{settings.app_version}...")

    # Step 1: Create adapters for every model in the registry
    # Each adapter knows how to talk to one specific model
    adapters = {}
    for name, config in MODEL_REGISTRY.items():
        if config.type == "ollama":
            adapters[name] = OllamaAdapter(
                model_name=name,
                base_url=config.url
            )
            logger.info(f"  Registered model: {name} ({config.type}, {config.size})")
        elif config.type == "vllm":
            adapters[name] = VLLMAdapter(
                model_name=name,
                base_url=config.url
            )
            logger.info(f"  Registered model: {name} ({config.type}, {config.size})")

    # Step 2: Create the Router (picks which model to use)
    llm_router = Router(adapters=adapters)

    # Step 3: Create the HealthChecker (background monitor)
    health_checker = HealthChecker(adapters=adapters)

    # Step 4: Create the FailoverHandler (auto-retry on failure)
    failover = FailoverHandler(adapters=adapters)

    # Step 5: Create the ConcurrencyHandler (request queue)
    concurrency = ConcurrencyHandler()

    # Step 6: Create the MemoryManager (RAM + GPU monitor)
    memory_manager = MemoryManager(
        warning_threshold=75.0,     # Warn at 75% memory usage
        critical_threshold=90.0,    # Alert at 90% memory usage
        check_interval=60           # Check every 60 seconds
    )

    # Step 7: Store everything on app.state so routes can access them
    # app.state is FastAPI's way of sharing objects across the whole app
    app.state.adapters = adapters
    app.state.router = llm_router
    app.state.failover = failover
    app.state.concurrency = concurrency
    app.state.memory = memory_manager

    # Step 8: Start background health checks + memory monitoring
    await health_checker.start()
    await memory_manager.start()
    app.state.health_checker = health_checker

    logger.info(f"LLMGate is ready! Running on http://{settings.host}:{settings.port}")
    logger.info(f"API docs available at http://localhost:{settings.port}/docs")

    # ── Hand control to FastAPI (server runs here) ──
    yield

    # ── SHUTDOWN ─────────────────────────────
    logger.info("Shutting down LLMGate...")

    # Stop the health checker and memory manager
    await health_checker.stop()
    await memory_manager.stop()

    # Close all HTTP connections to model servers
    for name, adapter in adapters.items():
        if hasattr(adapter, 'close'):
            await adapter.close()
            logger.info(f"  Closed connection to {name}")

    logger.info("Shutdown complete.")


# ─────────────────────────────────────────────
# CREATE THE APP
# ─────────────────────────────────────────────

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="""
    🚀 LLMGate — The Nginx for Local LLMs

    A production-ready orchestration layer for local AI models.
    Features:
    - **Multi-model routing** — smart routing based on request complexity
    - **Automatic failover** — if one model fails, another takes over
    - **Concurrency control** — handle many requests simultaneously
    - **Health monitoring** — continuous background health checks
    - **Unified API** — one interface for Ollama, vLLM, and more
    """,
    lifespan=lifespan   # Use our startup/shutdown logic
)

# Register all the routes from api/routes.py
# All endpoints will be available at /chat, /models, /health, /stats
app.include_router(api_router)

# Serve the dashboard HTML at /dashboard
@app.get("/dashboard", include_in_schema=False)
async def dashboard():
    path = os.path.join(os.path.dirname(__file__), "dashboard.html")
    return FileResponse(path)


# ─────────────────────────────────────────────
# RUN (when executed directly: python main.py)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True,        # Auto-restart when you change code (dev mode)
        log_level="info"
    )
