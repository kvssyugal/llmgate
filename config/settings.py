# config/settings.py
# ------------------
# This is the brain of configuration.
# All settings for the entire app live here.
# If you want to add a new model or change a port — you do it here.

from pydantic_settings import BaseSettings
from typing import List


class ModelConfig:
    """
    Represents one AI model that LLMGate knows about.
    Each model has a name, where it lives (url), and how smart/fast it is.
    """
    def __init__(self, name: str, url: str, type: str, size: str):
        self.name = name      # e.g. "llama3"
        self.url = url        # e.g. "http://localhost:11434"
        self.type = type      # "ollama" or "vllm"
        self.size = size      # "small", "medium", "large"


class Settings(BaseSettings):
    """
    Main settings for the whole LLMGate app.
    These can be overridden by environment variables.
    """

    # --- Server settings ---
    app_name: str = "LLMGate"
    app_version: str = "0.1.0"
    host: str = "0.0.0.0"       # Listen on all network interfaces
    port: int = 8000             # The port our API runs on

    # --- Routing settings ---
    # If a request doesn't specify a model, use this one
    default_model: str = "llama3"

    # --- Concurrency settings ---
    # Max number of requests we handle at the same time
    max_concurrent_requests: int = 10

    # --- Timeout settings ---
    # How long to wait for a model to respond before giving up (seconds)
    request_timeout: int = 60

    # --- Health check settings ---
    # How often to check if models are alive (seconds)
    health_check_interval: int = 30

    class Config:
        env_file = ".env"   # Load overrides from a .env file if it exists


# Create a single shared settings object — imported everywhere else
settings = Settings()

# --- Model Registry ---
# This is the list of all models LLMGate knows about.
# Add your models here. Each has a name, URL, type, and size.
MODELS = [
    ModelConfig(
        name="llama3",
        url="http://localhost:11434",   # Default Ollama port
        type="ollama",
        size="medium"
    ),
    ModelConfig(
        name="llama3:8b",
        url="http://localhost:11434",   # Same Ollama instance, different model
        type="ollama",
        size="small"                    # Smaller = faster, less smart
    ),
    # --- vLLM models ---
    # Uncomment these when you have vLLM running (Linux + NVIDIA GPU required)
    # ModelConfig(
    #     name="mistral",
    #     url="http://localhost:8001",   # Default vLLM port
    #     type="vllm",
    #     size="medium"
    # ),
    # ModelConfig(
    #     name="mixtral",
    #     url="http://localhost:8001",
    #     type="vllm",
    #     size="large"
    # ),
]

# Build a quick lookup dictionary: { "llama3": ModelConfig, ... }
MODEL_REGISTRY = {m.name: m for m in MODELS}
