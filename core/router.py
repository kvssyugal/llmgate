# core/router.py
# --------------
# The router is the brain of LLMGate.
# It decides: "Which model should handle THIS request?"
#
# Routing rules (simple version):
# - If the user specified a model → use that model
# - If the message is short/simple → use the smallest available model (faster)
# - If the message is long/complex → use a larger model (smarter)
# - If the chosen model is down → pick the next healthy one (failover)

import logging
from typing import Optional

from config.settings import MODEL_REGISTRY, settings

logger = logging.getLogger(__name__)


class Router:
    """
    Decides which model adapter handles each incoming request.

    Think of this like a traffic controller at an airport —
    it looks at the incoming flight (request) and decides
    which runway (model) it should land on.
    """

    def __init__(self, adapters: dict):
        """
        adapters: a dictionary of { model_name: AdapterInstance }
        e.g. { "llama3": OllamaAdapter(...), "llama3:8b": OllamaAdapter(...) }
        """
        self.adapters = adapters

    def pick_model(self, requested_model: Optional[str], message: str) -> str:
        """
        Given a request, return the name of the best model to use.

        Decision process:
        1. If user asked for a specific model, try to use it
        2. If that model is down, fall back to another healthy one
        3. If no model specified, pick based on message complexity
        4. If nothing is available, raise an error
        """

        # --- Step 1: User specified a model ---
        if requested_model:
            if requested_model in self.adapters:
                adapter = self.adapters[requested_model]
                if adapter.is_available:
                    logger.info(f"Using requested model: {requested_model}")
                    return requested_model
                else:
                    logger.warning(
                        f"Requested model '{requested_model}' is down. "
                        f"Trying fallback..."
                    )
            else:
                logger.warning(f"Unknown model '{requested_model}'. Auto-selecting...")

        # --- Step 2: Auto-select based on message complexity ---
        complexity = self._estimate_complexity(message)
        logger.info(f"Message complexity: {complexity}")

        # Get all healthy models
        healthy_models = [
            name for name, adapter in self.adapters.items()
            if adapter.is_available
        ]

        if not healthy_models:
            raise RuntimeError("No models are currently available. All models are down.")

        # Pick model based on complexity
        chosen = self._select_by_complexity(healthy_models, complexity)
        logger.info(f"Auto-selected model: {chosen}")
        return chosen

    def _estimate_complexity(self, message: str) -> str:
        """
        Simple heuristic to estimate how complex a request is.
        This is intentionally simple for now — can be made smarter later.

        Returns: "simple", "medium", or "complex"
        """
        word_count = len(message.split())

        # Very short messages are probably simple questions
        if word_count < 20:
            return "simple"
        # Medium length could go either way
        elif word_count < 100:
            return "medium"
        # Long messages probably need a smarter model
        else:
            return "complex"

    def _select_by_complexity(self, healthy_models: list, complexity: str) -> str:
        """
        Given healthy models and complexity level, pick the best one.

        Strategy:
        - simple   → prefer "small" models (faster, cheaper)
        - medium   → prefer "medium" models
        - complex  → prefer "large" models (smarter)
        - fallback → just use the default model
        """

        # Build a size map: { model_name: size }
        size_map = {
            name: MODEL_REGISTRY[name].size
            for name in healthy_models
            if name in MODEL_REGISTRY
        }

        # Target size based on complexity
        target_size = {
            "simple": "small",
            "medium": "medium",
            "complex": "large"
        }.get(complexity, "medium")

        # Try to find a model matching the target size
        for name, size in size_map.items():
            if size == target_size:
                return name

        # If no perfect match, fall back to default model if it's healthy
        if settings.default_model in healthy_models:
            return settings.default_model

        # Last resort: just use the first healthy model we have
        return healthy_models[0]
