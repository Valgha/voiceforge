"""Speech-to-text and text-to-speech providers."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from typing import Protocol

import httpx

from voiceforge.audio import SAMPLE_RATE, to_wav, tone


class STT(Protocol):
    async def transcribe(self, pcm: bytes) -> str: ...


class TTS(Protocol):
    sample_rate: int

    def stream(self, text: str) -> AsyncIterator[bytes]: ...


def _client(base_url: str | None, api_key: str | None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        headers={"Authorization": f"Bearer {api_key or os.environ.get('OPENAI_API_KEY', '')}"},
        timeout=30,
    )


class OpenAISTT:
    def __init__(
        self,
        model: str = "gpt-4o-mini-transcribe",
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self._http = _client(base_url, api_key)

    async def transcribe(self, pcm: bytes) -> str:
        response = await self._http.post(
            "/audio/transcriptions",
            data={"model": self.model, "response_format": "json"},
            files={"file": ("utterance.wav", to_wav(pcm), "audio/wav")},
        )
        response.raise_for_status()
        return str(response.json()["text"]).strip()


class OpenAITTS:
    """Streams raw 24 kHz PCM16 so playback can begin on the first chunk."""

    sample_rate = 24_000

    def __init__(
        self,
        model: str = "gpt-4o-mini-tts",
        voice: str = "alloy",
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.voice = voice
        self._http = _client(base_url, api_key)

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        body = {"model": self.model, "voice": self.voice, "input": text, "response_format": "pcm"}
        async with self._http.stream("POST", "/audio/speech", json=body) as response:
            response.raise_for_status()
            carry = b""
            async for chunk in response.aiter_bytes():
                chunk = carry + chunk
                cut = len(chunk) - len(chunk) % 2  # never split a 16-bit sample
                carry = chunk[cut:]
                if cut:
                    yield chunk[:cut]


class ScriptedSTT:
    """Returns queued transcripts; used by tests and the latency benchmark."""

    def __init__(self, transcripts: list[str], latency_s: float = 0.0) -> None:
        self.transcripts = list(transcripts)
        self.latency_s = latency_s

    async def transcribe(self, pcm: bytes) -> str:
        await asyncio.sleep(self.latency_s)
        return self.transcripts.pop(0) if self.transcripts else ""


class ToneTTS:
    """Offline TTS stand-in: ~60 ms of a soft tone per word, after a first-byte delay."""

    sample_rate = SAMPLE_RATE

    def __init__(self, first_byte_s: float = 0.0, chunk_s: float = 0.1, realtime: bool = False):
        self.first_byte_s = first_byte_s
        self.chunk_s = chunk_s
        self.realtime = realtime

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        await asyncio.sleep(self.first_byte_s)
        audio = tone(0.06 * max(1, len(text.split())), amplitude=0.05)
        step = int(self.chunk_s * self.sample_rate) * 2
        for i in range(0, len(audio), step):
            yield audio[i : i + step]
            await asyncio.sleep(self.chunk_s if self.realtime else 0)
