"""What the local model server is really running, read from Ollama itself.

**Why.** Ollama's context window is 4,096 tokens by default on a small board,
and when a conversation outgrows it, it drops the oldest messages without
saying so. The first to go is the operator's mission. ``/v1``, the interface the
harness uses, can neither set the window nor report it, so it is read from
Ollama's own interface instead.

Everything here only looks. An answer that does not come is ``None``.
"""

from __future__ import annotations

from typing import Any

import httpx

from droneserver.llm.providers import Route

#: Settings a model file may carry that change how the model answers.
DECODING_DEFAULTS = ("num_ctx", "temperature", "top_k", "top_p", "min_p", "repeat_penalty", "seed")


class ContextTooSmall(RuntimeError):
    """The loaded context window is smaller than ``--min-context``."""


class OllamaServer:
    def __init__(self, route: Route) -> None:
        self._root = route.provider.base_url.rstrip("/").removesuffix("/v1")
        self._model = route.wire_model

    async def _ask(self, method: str, path: str, body: dict | None = None) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as http:
                response = await http.request(method, self._root + path, json=body)
                answer = response.json() if response.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            return {}
        return answer if isinstance(answer, dict) else {}

    async def _loaded(self) -> dict[str, Any]:
        names = {self._model, f"{self._model}:latest"}
        for model in (await self._ask("GET", "/api/ps")).get("models") or []:
            if isinstance(model, dict) and model.get("name") in names:
                return model
        return {}

    async def context_length(self) -> int | None:
        """The window of the model as loaded now. ``None`` if it is not loaded or not said."""
        length = (await self._loaded()).get("context_length")
        return length if isinstance(length, int) and length > 0 else None

    async def describe(self) -> dict[str, Any]:
        shown = await self._ask("POST", "/api/show", {"model": self._model})
        details = shown.get("details") or {}
        defaults = {}
        for line in str(shown.get("parameters") or "").splitlines():
            name, _, value = line.strip().partition(" ")
            if name in DECODING_DEFAULTS:
                defaults[name] = value.strip()
        return {
            "version": (await self._ask("GET", "/api/version")).get("version"),
            "digest": (await self._loaded()).get("digest"),
            "quantization": details.get("quantization_level"),
            "parameter_size": details.get("parameter_size"),
            "decoding_defaults": defaults,
        }


def ollama_server(route: Route) -> OllamaServer | None:
    return OllamaServer(route) if route.provider.name == "ollama" else None
