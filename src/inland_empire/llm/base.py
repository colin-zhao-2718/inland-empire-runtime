from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any


class BaseLLMClient(ABC):
    @property
    @abstractmethod
    def provider_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def model_chain(self, use_fast_first: bool = False) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def chat_once(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    async def stream_chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        raise NotImplementedError

    @abstractmethod
    def generate_image_once(
        self,
        *,
        model: str,
        prompt: str,
        n: int,
        size: str,
        response_format: str,
    ) -> dict[str, Any]:
        raise NotImplementedError
