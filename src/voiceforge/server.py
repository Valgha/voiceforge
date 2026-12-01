"""WebSocket server.

Protocol (one socket per call):
  client -> server  binary: PCM16 mono 16 kHz audio, any chunk size
                    {"type": "text", "text": "..."}   typed turn (skips STT)
                    {"type": "hangup"}
  server -> client  {"type": "ready", "output_sample_rate": 24000}
                    binary: PCM16 mono agent audio at output_sample_rate
                    {"type": "speech_start" | "transcript" | "agent_delta" | "tool" |
                     "interrupt" | "metrics" | "transfer" | "error" | "summary", ...}
"""

# FastAPI resolves annotations at runtime; keep them un-stringified.
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from voiceforge import __version__
from voiceforge.agent import VoiceAgent, openai_chat_model
from voiceforge.session import CallSession
from voiceforge.speech import STT, TTS, OpenAISTT, OpenAITTS

log = logging.getLogger("voiceforge")
STATIC = Path(__file__).parent / "static"

Components = tuple[VoiceAgent, STT, TTS]


def openai_components() -> Components:
    return VoiceAgent(openai_chat_model()), OpenAISTT(), OpenAITTS()


def create_app(components: Callable[[], Components] | None = None) -> FastAPI:
    factory = components or openai_components
    app = FastAPI(title="VoiceForge", version=__version__)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        live = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("VOICEFORGE_LLM_API_KEY"))
        return {"status": "ok", "version": __version__, "providers_configured": live}

    @app.websocket("/ws")
    async def call(ws: WebSocket) -> None:
        await ws.accept()
        try:
            agent, stt, tts = factory()
        except Exception as exc:
            await ws.send_json({"type": "error", "message": f"providers unavailable: {exc}"})
            await ws.close()
            return

        async def send_json(event: dict[str, Any]) -> None:
            await ws.send_text(json.dumps(event, default=str))

        session = CallSession(agent, stt, tts, send_json, ws.send_bytes)
        await send_json({"type": "ready", "output_sample_rate": tts.sample_rate})
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes"):
                    await session.feed_audio(message["bytes"])
                elif message.get("text"):
                    event = json.loads(message["text"])
                    if event.get("type") == "text" and event.get("text", "").strip():
                        await session.feed_text(event["text"])
                    elif event.get("type") == "hangup":
                        break
        except WebSocketDisconnect:
            pass
        finally:
            await session.close()
            summary = session.summary()
            log.info("call ended: %s", summary)
            try:
                await send_json({"type": "summary", **summary})
                await ws.close()
            except RuntimeError:
                pass  # socket already closed by the client

    return app


def app_from_env() -> FastAPI:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    return create_app()
