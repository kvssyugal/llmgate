# api/routes.py
# -------------
# This is where all the API endpoints live.
# An endpoint is a URL your app can call.
#
# Our endpoints:
#   POST /chat       → Send a message, get a reply
#   GET  /models     → See all available models and their status
#   GET  /health     → Check if LLMGate is running fine
#   GET  /stats      → See concurrency stats

import time
import json
import logging
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from api.schemas import (
    ChatRequest, ChatResponse,
    ModelListResponse, ModelInfo,
    HealthResponse, ErrorResponse
)
from config.settings import settings, MODEL_REGISTRY

logger = logging.getLogger(__name__)

# APIRouter groups related endpoints together
# We'll register this with the main app in main.py
router = APIRouter()


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Send a message to an LLM",
    description="Send a message and get a response from the best available model."
)
async def chat(request: ChatRequest, req: Request):
    """
    The main endpoint. This is what your app calls to talk to an LLM.

    Flow:
    1. Validate the request (Pydantic does this automatically)
    2. Ask the router which model to use
    3. Submit the request through the concurrency handler
    4. Use failover handler to actually call the model (with retry)
    5. Return the response
    """

    # Get our shared services from the app state
    # (these are set up in main.py when the app starts)
    llm_router = req.app.state.router
    failover = req.app.state.failover
    concurrency = req.app.state.concurrency

    start_time = time.time()

    try:
        # Step 1: Decide which model to use
        chosen_model = llm_router.pick_model(
            requested_model=request.model,
            message=request.message
        )

        # Step 2: Execute with concurrency control + failover
        # concurrency.run ensures we don't exceed max simultaneous requests
        # failover.execute_with_failover handles retries if the model fails
        reply, model_used = await concurrency.run(
            failover.execute_with_failover,
            primary_model=chosen_model,
            message=request.message,
            system_prompt=request.system_prompt
        )

        # Calculate how long it took
        elapsed_ms = int((time.time() - start_time) * 1000)

        return ChatResponse(
            reply=reply,
            model_used=model_used,
            time_taken_ms=elapsed_ms,
            success=True
        )

    except RuntimeError as e:
        # All models failed — return a 503 Service Unavailable
        logger.error(f"All models failed for request: {e}")
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )
    except Exception as e:
        # Unexpected error
        logger.error(f"Unexpected error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@router.post(
    "/chat/stream",
    summary="Stream a response word by word",
    description="Same as /chat but streams the reply token by token — like ChatGPT typing."
)
async def chat_stream(request: ChatRequest, req: Request):
    """
    Streaming version of /chat.

    Instead of waiting for the full reply, this sends each word/chunk
    as soon as the model produces it using Server-Sent Events (SSE).

    SSE is a simple protocol:
    - Each chunk is sent as:  data: {"chunk": "word"}\n\n
    - The client reads these as they arrive and appends them
    - When done, we send: data: {"done": true}\n\n

    The dashboard uses this to show the typing effect.
    """
    llm_router = req.app.state.router
    adapters = req.app.state.adapters

    # Pick the model
    try:
        chosen_model = llm_router.pick_model(
            requested_model=request.model,
            message=request.message
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    adapter = adapters.get(chosen_model)
    if not adapter:
        raise HTTPException(status_code=404, detail=f"Model {chosen_model} not found")

    async def event_generator():
        """
        This function yields chunks as SSE events.
        FastAPI's StreamingResponse calls this and sends each chunk immediately.
        """
        try:
            # Send which model we're using first
            yield f"data: {json.dumps({'model': chosen_model})}\n\n"

            # Stream chunks from the adapter
            async for chunk in adapter.chat_stream(
                message=request.message,
                system_prompt=request.system_prompt
            ):
                # Send each chunk as an SSE event
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"

            # Signal that we're done
            yield f"data: {json.dumps({'done': True})}\n\n"

        except Exception as e:
            logger.error(f"Stream error: {e}")
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",     # SSE content type
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",      # Disable nginx buffering if behind proxy
        }
    )


@router.get(
    "/models",
    response_model=ModelListResponse,
    summary="List all available models",
    description="Returns all registered models and whether they are currently healthy."
)
async def list_models(req: Request):
    """
    Show all models LLMGate knows about and their current health status.
    Useful for dashboards, debugging, and choosing which model to use.
    """
    adapters = req.app.state.adapters

    model_list = []
    for name, adapter in adapters.items():
        config = MODEL_REGISTRY.get(name)
        model_list.append(ModelInfo(
            name=name,
            type=config.type if config else "unknown",
            size=config.size if config else "unknown",
            is_healthy=adapter.is_available
        ))

    return ModelListResponse(
        models=model_list,
        total=len(model_list)
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check LLMGate health",
    description="Quick check to see if LLMGate is running and how many models are available."
)
async def health_check(req: Request):
    """
    Health check endpoint.
    Used by monitoring tools, load balancers, and Docker to verify the service is up.
    Returns "healthy" if at least one model is available, "degraded" if none are.
    """
    adapters = req.app.state.adapters
    healthy_count = sum(1 for a in adapters.values() if a.is_available)

    status = "healthy" if healthy_count > 0 else "degraded"

    return HealthResponse(
        status=status,
        version=settings.app_version,
        models_available=healthy_count
    )


@router.get(
    "/stats",
    summary="Concurrency statistics",
    description="See how many requests are currently active and system capacity."
)
async def stats(req: Request):
    """
    Returns live stats about request handling and memory usage.
    Useful for monitoring load and performance.
    """
    concurrency = req.app.state.concurrency
    memory = req.app.state.memory
    return {
        "concurrency": concurrency.stats,
        "memory": memory.report(),
        "app": {
            "name": settings.app_name,
            "version": settings.app_version
        }
    }
