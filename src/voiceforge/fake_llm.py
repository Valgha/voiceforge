"""A scripted chat model that streams like a real one (for tests and the latency benchmark)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field


class ScriptedChatModel(BaseChatModel):
    """Replays ``responses`` in order.

    Each response is either reply text or ``{"tool": name, "args": {...}}``. Streaming honours
    ``first_token_s`` (time to first token) and ``tokens_per_s`` so pipeline latency can be
    simulated realistically.
    """

    responses: list[str | dict[str, Any]] = Field(default_factory=list)
    first_token_s: float = 0.0
    tokens_per_s: float = 0.0
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:
        return self

    def _next(self) -> str | dict[str, Any]:
        item = self.responses[self.calls] if self.calls < len(self.responses) else "Okay."
        self.calls += 1
        return item

    @staticmethod
    def _message(item: str | dict[str, Any]) -> AIMessage:
        if isinstance(item, dict):
            call = {"name": item["tool"], "args": item.get("args", {}), "id": f"call_{id(item)}"}
            return AIMessage("", tool_calls=[call])
        return AIMessage(item)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._message(self._next()))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        raise NotImplementedError("use the async API")

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        item = self._next()
        await asyncio.sleep(self.first_token_s)
        if isinstance(item, dict):
            chunk = AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": item["tool"],
                        "args": json.dumps(item.get("args", {})),
                        "id": f"call_{self.calls}",
                        "index": 0,
                    }
                ],
            )
            yield ChatGenerationChunk(message=chunk)
            return
        words = item.split(" ")
        for i, word in enumerate(words):
            token = word if i == 0 else " " + word
            gen = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager is not None:
                await run_manager.on_llm_new_token(token, chunk=gen)
            yield gen
            if self.tokens_per_s:
                await asyncio.sleep(1 / self.tokens_per_s)
