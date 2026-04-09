# adapters/vllm.py
# ----------------
# This is the vLLM adapter.
# Its ONE job: know how to talk to a vLLM server.
#
# Key difference from Ollama:
# vLLM uses the OpenAI API format — the same format as ChatGPT's API.
# This means if you've ever used OpenAI, this will look familiar.
#
# vLLM endpoint:  POST http://localhost:8001/v1/chat/completions
# Ollama endpoint: POST http://localhost:11434/api/chat
#
# Same idea, different shape. Our adapter handles the difference
# so the rest of the app never has to care.

import httpx
import logging
from typing import Optional

from adapters.base import BaseAdapter

logger = logging.getLogger(__name__)


class VLLMAdapter(BaseAdapter):
    """
    Handles all communication with a vLLM server.

    vLLM's API (OpenAI-compatible format):
    POST http://localhost:8001/v1/chat/completions
    {
        "model": "mistral",
        "messages": [
            {"role": "system", "content": "You are helpful"},
            {"role": "user",   "content": "What is Python?"}
        ],
        "max_tokens": 1024,
        "temperature": 0.7
    }

    Response looks like:
    {
        "choices": [
            {
                "message": {
                    "content": "Python is a programming language..."
                }
            }
        ],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 45,
            "total_tokens": 57
        }
    }
    """

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://localhost:8001",
        max_tokens: int = 1024,
        temperature: float = 0.7
    ):
        super().__init__(model_name, base_url)
        self.max_tokens = max_tokens        # Max length of the response
        self.temperature = temperature      # 0 = focused/deterministic, 1 = creative/random
        self.client = httpx.AsyncClient(timeout=120.0)  # vLLM can be slower for big models

    async def chat(
        self,
        message: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Send a message to vLLM and return the model's reply.

        vLLM uses OpenAI's format, so:
        - Messages are a list with "role" and "content"
        - "system" role = instructions for the model
        - "user" role = the actual question
        - Response is nested under choices[0].message.content
        """

        # Build the messages list in OpenAI format
        messages = []

        # Add system prompt if provided
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        # Add the user's message
        messages.append({
            "role": "user",
            "content": message
        })

        # Build the full request payload
        payload = {
            "model": self.model_name,       # e.g. "mistral", "llama3", "phi3"
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False                 # No streaming for now
        }

        logger.info(f"Sending request to vLLM model: {self.model_name}")

        # Send to vLLM's OpenAI-compatible endpoint
        response = await self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload
        )

        # Raise an error if vLLM returned a bad status
        response.raise_for_status()

        data = response.json()

        # vLLM response structure:
        # { "choices": [ { "message": { "content": "the answer" } } ] }
        reply = data["choices"][0]["message"]["content"]

        # Log token usage if available (useful for monitoring costs/limits)
        usage = data.get("usage", {})
        if usage:
            logger.info(
                f"vLLM token usage — "
                f"prompt: {usage.get('prompt_tokens', '?')}, "
                f"completion: {usage.get('completion_tokens', '?')}, "
                f"total: {usage.get('total_tokens', '?')}"
            )

        logger.info(f"Got reply from vLLM {self.model_name} ({len(reply)} chars)")
        return reply

    async def health_check(self) -> bool:
        """
        Check if vLLM is running and our model is loaded.

        vLLM has a /v1/models endpoint that lists all loaded models.
        If our model appears in the list → healthy.
        """
        try:
            response = await self.client.get(
                f"{self.base_url}/v1/models",
                timeout=5.0
            )

            if response.status_code == 200:
                data = response.json()
                # data["data"] is a list of model objects, each with an "id" field
                loaded_models = [m["id"] for m in data.get("data", [])]
                logger.debug(f"vLLM loaded models: {loaded_models}")

                # Check if our model is in the list
                self.is_available = any(
                    self.model_name in model_id
                    for model_id in loaded_models
                )
                return self.is_available

        except Exception as e:
            logger.warning(f"vLLM health check failed for {self.model_name}: {e}")
            self.is_available = False

        return False

    async def get_model_info(self) -> dict:
        """
        Get info about this model from vLLM's model list endpoint.
        """
        try:
            response = await self.client.get(
                f"{self.base_url}/v1/models",
                timeout=10.0
            )
            if response.status_code == 200:
                data = response.json()
                # Find our specific model in the list
                for model in data.get("data", []):
                    if self.model_name in model.get("id", ""):
                        return model
        except Exception as e:
            logger.warning(f"Could not get vLLM model info for {self.model_name}: {e}")

        return {"id": self.model_name, "status": "unknown"}

    async def close(self):
        """Clean up the HTTP connection."""
        await self.client.aclose()
