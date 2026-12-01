"""A LangGraph tool-calling agent for phone scheduling at a dental clinic.

Graph: START -> agent --(tool calls?)--> tools -> agent ... -> END
Conversation state is checkpointed per call (thread_id), so each turn only sends the new user
utterance. Tokens are streamed out of the graph as they are generated.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

SYSTEM_PROMPT = """You are Ava, the phone receptionist for Brightsmile Dental.
You are speaking on a live phone call: answers are read aloud by text-to-speech.
- Keep replies to one or two short sentences. No lists, markdown, emojis or URLs.
- Say times naturally ("ten thirty in the morning"), never "10:30".
- Use the tools to check availability before offering times, and to book or cancel.
- Before booking, confirm the caller's name, the day and the time.
- If the caller has a medical emergency, asks for a person, or needs something you
  cannot do with your tools, call transfer_to_human.
Today is {today}."""

SLOTS = ["09:00", "09:30", "10:00", "10:30", "11:00", "14:00", "14:30", "15:00", "15:30", "16:00"]


@dataclass
class Booking:
    confirmation: str
    name: str
    day: str
    time: str
    reason: str


@dataclass
class Clinic:
    """Per-call mutable world state that the tools act on."""

    today: date = field(default_factory=date.today)
    booked: dict[tuple[str, str], Booking] = field(default_factory=dict)
    transferred: str | None = None

    def free_slots(self, day: str) -> list[str]:
        d = date.fromisoformat(day)
        if d.weekday() >= 5 or d < self.today:
            return []
        return [s for s in SLOTS if (day, s) not in self.booked]


def build_tools(clinic: Clinic) -> list[BaseTool]:
    @tool
    def check_availability(day: str) -> str:
        """List open appointment times on a day. `day` is an ISO date, e.g. 2026-12-03."""
        try:
            slots = clinic.free_slots(day)
        except ValueError:
            return "Invalid date. Use YYYY-MM-DD."
        return f"Open times on {day}: {', '.join(slots)}" if slots else f"No openings on {day}."

    @tool
    def book_appointment(name: str, day: str, time: str, reason: str) -> str:
        """Book an appointment. `day` is YYYY-MM-DD, `time` is HH:MM from check_availability."""
        try:
            if time not in clinic.free_slots(day):
                return f"{time} on {day} is not available."
        except ValueError:
            return "Invalid date. Use YYYY-MM-DD."
        booking = Booking(f"BS-{uuid.uuid4().hex[:6].upper()}", name, day, time, reason)
        clinic.booked[(day, time)] = booking
        return f"Booked. Confirmation {booking.confirmation} for {name} on {day} at {time}."

    @tool
    def cancel_appointment(confirmation: str) -> str:
        """Cancel an appointment by its confirmation code (e.g. BS-1A2B3C)."""
        for key, booking in list(clinic.booked.items()):
            if booking.confirmation == confirmation.upper():
                del clinic.booked[key]
                return f"Cancelled {booking.confirmation}."
        return "No appointment found with that confirmation code."

    @tool
    def transfer_to_human(reason: str) -> str:
        """Transfer the caller to a human staff member."""
        clinic.transferred = reason
        return "Transfer initiated. Tell the caller you are connecting them now."

    return [check_availability, book_appointment, cancel_appointment, transfer_to_human]


@dataclass
class ToolEvent:
    name: str
    args: dict[str, Any]
    result: str


class VoiceAgent:
    def __init__(self, model: BaseChatModel, clinic: Clinic | None = None) -> None:
        self.clinic = clinic or Clinic()
        self.thread_id = uuid.uuid4().hex
        tools = build_tools(self.clinic)
        bound = model.bind_tools(tools)
        system = SYSTEM_PROMPT.format(today=f"{self.clinic.today:%A %Y-%m-%d}")

        async def agent_node(state: MessagesState) -> dict[str, list[Any]]:
            response = await bound.ainvoke([SystemMessage(system), *state["messages"]])
            return {"messages": [response]}

        graph = StateGraph(MessagesState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", ToolNode(tools))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", tools_condition)
        graph.add_edge("tools", "agent")
        self.graph = graph.compile(checkpointer=InMemorySaver())
        self._config: Any = {"configurable": {"thread_id": self.thread_id}}

    async def respond(
        self, user_text: str, on_tool: Callable[[ToolEvent], None] | None = None
    ) -> AsyncIterator[str]:
        """Yield the spoken reply as text deltas. Tool round-trips happen inside the graph."""
        pending: dict[str, tuple[str, dict[str, Any]]] = {}
        async for message, meta in self.graph.astream(
            {"messages": [HumanMessage(user_text)]}, self._config, stream_mode="messages"
        ):
            node = meta.get("langgraph_node") if isinstance(meta, dict) else None
            if node == "agent" and isinstance(message, AIMessageChunk | AIMessage):
                for call in getattr(message, "tool_calls", []) or []:
                    if call.get("id"):
                        pending[call["id"]] = (call["name"], call.get("args", {}))
                if isinstance(message.content, str) and message.content:
                    yield message.content
            elif node == "tools" and isinstance(message, ToolMessage) and on_tool is not None:
                name, args = pending.get(message.tool_call_id, (message.name or "?", {}))
                on_tool(ToolEvent(name, args, str(message.content)))

    async def mark_interrupted(self, spoken: str) -> None:
        """Rewrite the last assistant message to what the caller actually heard.

        After a barge-in the model must not believe it said things that were never played,
        otherwise it will refer back to them ("as I mentioned...").
        """
        state = await self.graph.aget_state(self._config)
        messages = state.values.get("messages", [])
        last = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if last is None or last.tool_calls:
            return
        heard = f"{spoken.strip()} [interrupted by caller]".strip()
        await self.graph.aupdate_state(self._config, {"messages": [AIMessage(heard, id=last.id)]})


def openai_chat_model() -> BaseChatModel:
    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    key = os.environ.get("VOICEFORGE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")

    return ChatOpenAI(
        model=os.environ.get("VOICEFORGE_LLM_MODEL", "gpt-4o-mini"),
        base_url=os.environ.get("VOICEFORGE_LLM_BASE_URL") or None,  # e.g. llm-gateway
        api_key=SecretStr(key) if key else None,
        temperature=0.3,
        streaming=True,
    )


def next_weekday(today: date, weekday: int) -> date:
    return today + timedelta(days=(weekday - today.weekday()) % 7 or 7)
