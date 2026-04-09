# adapters/ollama.py
# ------------------
# This is the Ollama adapter.
# Its ONE job: know how to talk to Ollama's API.
# The rest of the app doesn't know or care about Ollama's specific API format —
# it just calls .chat() and gets a reply back.

import httpx                          # Modern async HTTP client (like requests, but async)
import json
import time
import logging
from typing import Optional, AsyncGenerator

from adapters.base import BaseAdapter  # Import the blueprint we must follow

# Set up logging so we can see what's happening in the terminal
logger = logging.getLogger(__name__)


class OllamaAdapter(BaseAdapter):
    """
    Handles all communication with an Ollama server.

    Ollama's API works like this:
    POST http://localhost:11434/api/chat
    {
        "model": "llama3",
        "messages": [{"role": "user", "content": "your message"}],
        "stream": false
    }

    We wrap this in a clean .chat() method so the rest of the app
    never has to know these details.
    """

    def __init__(self, model_name: str, base_url: str = "http://localhost:11434"):
        super().__init__(model_name, base_url)
        # httpx.AsyncClient is like a reusable connection to the server
        # timeout=60 means: give up after 60 seconds of waiting
        self.client = httpx.AsyncClient(timeout=60.0)

    async def chat(
        self,
        message: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Send a message to Ollama and return the model's reply.

        How it works:
        1. Build the message list (Ollama expects a specific format)
        2. POST it to Ollama's /api/chat endpoint
        3. Pull the reply text out of the response
        4. Return it as a plain string
        """

        # Build the messages list
        # If a system prompt is given, it goes first as a "system" message
        messages = []
        if system_prompt:
            messages.append({
                "role": "system",       # "system" = instructions for the model
                "content": system_prompt
            })
        messages.append({
            "role": "user",             # "user" = the actual question
            "content": message
        })

        # Build the full request body
        payload = {
            "model": self.model_name,   # e.g. "llama3"
            "messages": messages,
            "stream": False             # False = wait for full response, don't stream
        }

        logger.info(f"Sending request to Ollama model: {self.model_name}")

        # Send the request to Ollama
        response = await self.client.post(
            f"{self.base_url}/api/chat",    # Ollama's chat endpoint
            json=payload                     # Send as JSON
        )

        # If Ollama returned an error (4xx or 5xx), raise an exception
        response.raise_for_status()

        # Parse the JSON response
        data = response.json()

        # Ollama returns: { "message": { "content": "the reply text" }, ... }
        reply = data["message"]["content"]

        logger.info(f"Got reply from {self.model_name} ({len(reply)} chars)")
        return reply

    async def health_check(self) -> bool:
        """
        Check if Ollama is running and our model is available.
        We ping Ollama's /api/tags endpoint which lists all installed models.
        If our model is in the list → healthy. Otherwise → not healthy.
        """
        try:
            response = await self.client.get(
                f"{self.base_url}/api/tags",
                timeout=5.0     # Quick timeout — health checks should be fast
            )
            if response.status_code == 200:
                data = response.json()
                # data["models"] is a list of installed model objects
                installed = [m["name"] for m in data.get("models", [])]
                # Check if our model name appears in any installed model name
                self.is_available = any(self.model_name in name for name in installed)
                return self.is_available
        except Exception as e:
            logger.warning(f"Health check failed for {self.model_name}: {e}")
            self.is_available = False
        return False

    async def get_model_info(self) -> dict:
        """
        Get details about this model from Ollama.
        Returns a simple dictionary with the info.
        """
        try:
            response = await self.client.post(
                f"{self.base_url}/api/show",
                json={"name": self.model_name},
                timeout=10.0
            )
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            logger.warning(f"Could not get model info for {self.model_name}: {e}")
        return {"name": self.model_name, "status": "unknown"}

    async def chat_stream(
        self,
        message: str,
        system_prompt: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        """
        Stream a response word by word — like ChatGPT's typing effect.

        Instead of waiting for the full reply, this yields each small chunk
        as soon as Ollama produces it. The caller gets words in real time.

        How streaming works with Ollama:
        - We send the same request but with "stream": true
        - Ollama sends back many small JSON lines, one per token (word/chunk)
        - Each line looks like: {"message": {"content": "word"}, "done": false}
        - The last line has "done": true — that's when we stop
        - We yield each content chunk as it arrives
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": message})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": True      # ← This is the key difference
        }

        logger.info(f"Starting stream from Ollama model: {self.model_name}")

        # Use a streaming HTTP client — reads response line by line
        async with httpx.AsyncClient(timeout=120.0) as stream_client:
            async with stream_client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload
            ) as response:
                response.raise_for_status()

                # Read the response line by line as they arrive
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue    # Skip empty lines

                    try:
                        data = json.loads(line)
                        # Extract the text chunk
                        chunk = data.get("message", {}).get("content", "")
                        if chunk:
                            yield chunk     # Send this chunk to the caller immediately

                        # If done=true, Ollama is finished
                        if data.get("done", False):
                            logger.info(f"Stream complete from {self.model_name}")
                            break
                    except json.JSONDecodeError:
                        continue    # Skip malformed lines

    async def close(self):
        """Clean up the HTTP connection when we're done."""
        await self.client.aclose()
