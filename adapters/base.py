# adapters/base.py
# ----------------
# A "base adapter" is like a blueprint or a contract.
# It says: "Every adapter (Ollama, vLLM, anything else) MUST have these methods."
# This means our router can talk to ANY model the exact same way —
# it doesn't care if it's Ollama or vLLM underneath.
#
# This is a design pattern called "abstraction."
# Think of it like a power socket — every plug has the same shape,
# even though the device behind it is different.

from abc import ABC, abstractmethod  # ABC = Abstract Base Class
from typing import Optional


class BaseAdapter(ABC):
    """
    Every model adapter must inherit from this class.
    If an adapter doesn't implement these methods, Python will raise an error.
    This guarantees consistency across all adapters.
    """

    def __init__(self, model_name: str, base_url: str):
        self.model_name = model_name    # e.g. "llama3"
        self.base_url = base_url        # e.g. "http://localhost:11434"
        self.is_available = False       # Starts as unknown until health check runs

    @abstractmethod
    async def chat(
        self,
        message: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Send a message to the model and get a reply back.

        - message: The user's question or input
        - system_prompt: Optional instructions for how the model should behave
        - Returns: The model's reply as a string
        """
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """
        Check if this model is alive and reachable.
        Returns True if healthy, False if not.
        Called periodically to detect when models go down.
        """
        pass

    @abstractmethod
    async def get_model_info(self) -> dict:
        """
        Get basic info about this model (name, version, size, etc.)
        Returns a dictionary with model details.
        """
        pass

    def __repr__(self):
        """How this adapter is shown in logs: e.g. OllamaAdapter(llama3)"""
        return f"{self.__class__.__name__}({self.model_name})"
