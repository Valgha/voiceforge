"""One phone call: audio in -> VAD -> STT -> agent -> sentence-streamed TTS -> audio out.

LLM generation and speech synthesis run as two concurrent tasks joined by a queue of sentences,
so the caller starts hearing the first sentence while later ones are still being generated.
If the caller starts talking while the agent is speaking (barge-in), both tasks are cancelled,
the client is told to flush its playback buffer, and the agent's memory is rewritten to what
was actually heard.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from voiceforge.agent import ToolEvent, VoiceAgent
from voiceforge.audio import FRAME_BYTES, EnergyVAD, VADEvent
from voiceforge.speech import STT, TTS
from voiceforge.text_stream import SentenceBuffer

log = logging.getLogger("voiceforge")

SendJSON = Callable[[dict[str, Any]], Awaitable[None]]
SendAudio = Callable[[bytes], Awaitable[None]]


@dataclass
class TurnMetrics:
    turn: int
    user_text: str = ""
    stt_ms: float | None = None
    first_token_ms: float | None = None  # end of user speech -> first LLM token
    first_audio_ms: float | None = None  # end of user speech -> first agent audio byte
    total_ms: float | None = None
    interrupted: bool = False
    tools: list[str] = field(default_factory=list)


class CallSession:
    def __init__(
        self,
        agent: VoiceAgent,
        stt: STT,
        tts: TTS,
        send_json: SendJSON,
        send_audio: SendAudio,
        vad: EnergyVAD | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.agent = agent
        self.stt = stt
        self.tts = tts
        self.vad = vad or EnergyVAD()
        self._send_json = send_json
        self._send_audio = send_audio
        self._clock = clock
        self._turn_task: asyncio.Task[None] | None = None
        self._pending = b""
        self._background: set[asyncio.Future[None]] = set()
        self.turns: list[TurnMetrics] = []
        self.barge_in_ms: list[float] = []

    @property
    def speaking(self) -> bool:
        return self._turn_task is not None and not self._turn_task.done()

    # -- input ---------------------------------------------------------------------------------

    async def feed_audio(self, data: bytes) -> None:
        """Accept PCM16 16 kHz mono in any chunk size; VAD runs on 20 ms frames."""
        self._pending += data
        while len(self._pending) >= FRAME_BYTES:
            frame, self._pending = self._pending[:FRAME_BYTES], self._pending[FRAME_BYTES:]
            result = self.vad.process(frame)
            if result is None:
                continue
            if result.event is VADEvent.SPEECH_START:
                await self._send_json({"type": "speech_start"})
                if self.speaking:
                    await self.interrupt()
            else:
                end_of_speech = self._clock()
                self._start_turn(audio=result.audio, end_of_speech=end_of_speech)

    async def feed_text(self, text: str) -> None:
        """Text turns (typed input, tests): skip VAD and STT."""
        if self.speaking:
            await self.interrupt()
        self._start_turn(text=text, end_of_speech=self._clock())

    async def interrupt(self) -> None:
        started = self._clock()
        task = self._turn_task
        if task is None or task.done():
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await self._send_json({"type": "interrupt"})
        self.barge_in_ms.append((self._clock() - started) * 1000)

    async def close(self) -> None:
        if self.speaking:
            await self.interrupt()

    # -- one turn ------------------------------------------------------------------------------

    def _start_turn(self, *, end_of_speech: float, audio: bytes = b"", text: str = "") -> None:
        metrics = TurnMetrics(turn=len(self.turns) + 1)
        self.turns.append(metrics)
        self._turn_task = asyncio.create_task(self._run_turn(metrics, end_of_speech, audio, text))

    def _ms_since(self, t0: float) -> float:
        return round((self._clock() - t0) * 1000, 1)

    async def _run_turn(self, m: TurnMetrics, t0: float, audio: bytes, text: str) -> None:
        spoken: list[str] = []
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        try:
            if not text:
                text = await self.stt.transcribe(audio)
                m.stt_ms = self._ms_since(t0)
            m.user_text = text
            if not text.strip():
                return
            await self._send_json({"type": "transcript", "role": "user", "text": text})

            def on_tool(event: ToolEvent) -> None:
                m.tools.append(event.name)
                # Tool callbacks are sync; keep a reference so the send task can't be GC'd.
                task = asyncio.ensure_future(self._send_json({"type": "tool", **asdict(event)}))
                self._background.add(task)
                task.add_done_callback(self._background.discard)

            async def produce() -> None:
                buffer = SentenceBuffer()
                try:
                    async for delta in self.agent.respond(text, on_tool=on_tool):
                        if m.first_token_ms is None:
                            m.first_token_ms = self._ms_since(t0)
                        await self._send_json({"type": "agent_delta", "text": delta})
                        for sentence in buffer.push(delta):
                            await sentences.put(sentence)
                    if rest := buffer.flush():
                        await sentences.put(rest)
                finally:
                    await sentences.put(None)

            async def speak() -> None:
                while (sentence := await sentences.get()) is not None:
                    async for chunk in self.tts.stream(sentence):
                        if m.first_audio_ms is None:
                            m.first_audio_ms = self._ms_since(t0)
                        await self._send_audio(chunk)
                    spoken.append(sentence)

            async with asyncio.TaskGroup() as group:
                group.create_task(produce())
                group.create_task(speak())
            m.total_ms = self._ms_since(t0)
            if self.agent.clinic.transferred:
                await self._send_json({"type": "transfer", "reason": self.agent.clinic.transferred})
        except asyncio.CancelledError:
            m.interrupted = True
            await self.agent.mark_interrupted(" ".join(spoken))
            raise
        except Exception as exc:
            log.exception("turn failed")
            await self._send_json({"type": "error", "message": str(exc)})
        finally:
            await self._send_json({"type": "metrics", **asdict(m)})

    def summary(self) -> dict[str, Any]:
        done = [t for t in self.turns if t.first_audio_ms is not None]
        audio = sorted(t.first_audio_ms for t in done if t.first_audio_ms is not None)
        return {
            "turns": len(self.turns),
            "interrupted": sum(t.interrupted for t in self.turns),
            "p50_first_audio_ms": audio[len(audio) // 2] if audio else None,
            "barge_in_ms": self.barge_in_ms,
            "transferred": self.agent.clinic.transferred is not None,
        }
