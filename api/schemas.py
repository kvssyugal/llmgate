# api/schemas.py
# --------------
# Schemas define the SHAPE of data coming in and going out of our API.
# Think of them as contracts:
#   - "If you send me a request, it MUST look like this"
#   - "My response will ALWAYS look like this"
# Pydantic automatically validates everything and gives clear error messages.

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


# ─────────────────────────────────────────────
# REQUEST schemas (data coming IN to our API)
# ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    """
    What a user sends when they want to chat with a model.

    Example JSON they'd send:
    {
        "message": "What is Python?",
        "model": "llama3",       ← optional, we'll pick one if not given
        "stream": false          ← optional, do they want a streaming response?
    }
    """
    message: str = Field(
        ...,                              # "..." means this field is required
        min_length=1,                     # Must have at least 1 character
        max_length=10000,                 # Can't be longer than 10,000 chars
        description="The message to send to the model"
    )
    model: Optional[str] = Field(
        default=None,                     # If not given, router will pick one
        description="Which model to use. If not provided, one is chosen automatically."
    )
    stream: bool = Field(
        default=False,
        description="If true, response streams back word by word (like ChatGPT typing effect)"
    )
    system_prompt: Optional[str] = Field(
        default=None,
        description="Optional instructions to give the model before your message"
    )


class ModelListRequest(BaseModel):
    """
    Request to see what models are available.
    No fields needed — just hit the endpoint.
    """
    pass


# ─────────────────────────────────────────────
# RESPONSE schemas (data going OUT from our API)
# ─────────────────────────────────────────────

class ChatResponse(BaseModel):
    """
    What we send back after the model answers.

    Example response:
    {
        "reply": "Python is a programming language...",
        "model_used": "llama3",
        "time_taken_ms": 1243,
        "success": true
    }
    """
    reply: str = Field(description="The model's answer")
    model_used: str = Field(description="Which model actually handled this request")
    time_taken_ms: int = Field(description="How long the request took in milliseconds")
    success: bool = Field(default=True, description="Was the request successful?")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ModelInfo(BaseModel):
    """
    Information about a single available model.
    """
    name: str
    type: str           # "ollama" or "vllm"
    size: str           # "small", "medium", "large"
    is_healthy: bool    # Is it currently running and reachable?


class ModelListResponse(BaseModel):
    """
    The list of all available models and their status.

    Example:
    {
        "models": [
            { "name": "llama3", "type": "ollama", "size": "medium", "is_healthy": true },
            { "name": "llama3:8b", "type": "ollama", "size": "small", "is_healthy": true }
        ],
        "total": 2
    }
    """
    models: list[ModelInfo]
    total: int


class HealthResponse(BaseModel):
    """
    Tells you if LLMGate itself is running fine.
    """
    status: str             # "healthy" or "degraded"
    version: str
    models_available: int   # How many models are currently reachable
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ErrorResponse(BaseModel):
    """
    What we send back when something goes wrong.

    Example:
    {
        "error": "Model not found",
        "detail": "No model named 'gpt5' is registered",
        "success": false
    }
    """
    error: str
    detail: Optional[str] = None
    success: bool = False
