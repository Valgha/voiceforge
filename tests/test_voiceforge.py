import asyncio
import json
from datetime import date
from typing import Any

from fastapi.testclient import TestClient

from voiceforge.agent import Clinic, VoiceAgent
from voiceforge.audio import EnergyVAD, VADEvent, frames, silence, tone
from voiceforge.fake_llm import ScriptedChatModel
from voiceforge.server import create_app
from voiceforge.session import CallSession
from voiceforge.speech import ScriptedSTT, ToneTTS
from voiceforge.text_stream import SentenceBuffer

TODAY = date(2026, 12, 1)  # a Tuesday


def run_vad(pcm: bytes, vad: EnergyVAD) -> list[tuple[int, VADEvent, int]]:
    events = []
    for i, frame in enumerate(frames(pcm)):
        result = vad.process(frame)
        if result is not None:
            events.append((i, result.event, len(result.audio)))
    return events


def test_vad_detects_utterance_with_preroll_and_hangover() -> None:
    vad = EnergyVAD(hangover_frames=10, preroll_frames=5)
    pcm = silence(0.5, noise=0.002) + tone(0.6) + silence(0.5, noise=0.002)
    events = run_vad(pcm, vad)
    assert [e for _, e, _ in events] == [VADEvent.SPEECH_START, VADEvent.SPEECH_END]
    (start_i, _, _), (end_i, _, audio_len) = events
    assert 25 <= start_i <= 28  # 0.5 s of silence = 25 frames, then 3-frame onset debounce
    assert end_i - start_i >= 30  # utterance (0.6 s) plus hangover
    assert audio_len >= len(tone(0.6))  # pre-roll means the onset isn't clipped


def test_vad_ignores_short_clicks_and_adapts_to_noise() -> None:
    vad = EnergyVAD()
    click = tone(0.04)  # 2 frames: below the 3-frame onset debounce
    assert run_vad(silence(0.3) + click + silence(0.3), vad) == []
    noisy = EnergyVAD()
    run_vad(silence(2.0, noise=0.02), noisy)  # steady background noise is not speech
    assert not noisy.in_speech
    assert noisy.noise_floor_db > -40


def test_sentence_buffer_streams_sentences_early() -> None:
    buf = SentenceBuffer(min_chars=12)
    out = []
    for token in [
        "Sure.",
        "We",
        "have",
        "Dr.",
        "Patel",
        "at",
        "ten.",
        "Does",
        "that",
        "work?",
        "Great",
    ]:
        out += buf.push(token + " ")
    assert out == ["Sure. We have Dr.", "Patel at ten.", "Does that work?"]
    assert buf.flush() == "Great"


def test_sentence_buffer_splits_run_on_clauses() -> None:
    buf = SentenceBuffer(max_chars=40)
    out = buf.push("We are open on weekdays from nine until five, and on Saturdays until noon ")
    assert out == ["We are open on weekdays from nine until five,"]


class Sink:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.audio: list[bytes] = []

    async def json(self, event: dict[str, Any]) -> None:
        self.events.append(event)

    async def bytes(self, data: bytes) -> None:
        self.audio.append(data)

    def types(self) -> list[str]:
        return [e["type"] for e in self.events]


def make_session(responses: list[Any], tts: ToneTTS | None = None, stt: ScriptedSTT | None = None):
    agent = VoiceAgent(ScriptedChatModel(responses=responses), Clinic(today=TODAY))
    sink = Sink()
    session = CallSession(agent, stt or ScriptedSTT([]), tts or ToneTTS(), sink.json, sink.bytes)
    return session, sink, agent


async def finish(session: CallSession) -> None:
    assert session._turn_task is not None
    await session._turn_task


async def test_text_turn_with_tool_call_streams_audio_and_metrics() -> None:
    session, sink, _ = make_session(
        [
            {"tool": "check_availability", "args": {"day": "2026-12-03"}},
            "Thursday has nine and ten open. Which would you like?",
        ]
    )
    await session.feed_text("Anything on Thursday?")
    await finish(session)
    await asyncio.sleep(0)  # let the tool-event task flush
    assert sink.audio, "agent audio was streamed"
    assert "tool" in sink.types()
    metrics = next(e for e in sink.events if e["type"] == "metrics")
    assert metrics["tools"] == ["check_availability"]
    assert metrics["first_token_ms"] is not None and metrics["first_audio_ms"] is not None
    assert metrics["first_token_ms"] <= metrics["first_audio_ms"] <= metrics["total_ms"]


async def test_audio_turn_goes_through_vad_and_stt() -> None:
    session, sink, _ = make_session(["Hello, how can I help?"], stt=ScriptedSTT(["hi there"]))
    await session.feed_audio(silence(0.3) + tone(0.5) + silence(0.7))
    await finish(session)
    assert sink.types()[:2] == ["speech_start", "transcript"]
    assert sink.events[1]["text"] == "hi there"
    assert session.turns[0].stt_ms is not None


async def test_barge_in_cancels_speech_and_rewrites_memory() -> None:
    slow_tts = ToneTTS(chunk_s=0.05, realtime=True)
    session, sink, agent = make_session(
        ["Our clinic opens at nine. We also have evening hours on Wednesdays.", "Sure."],
        tts=slow_tts,
    )
    await session.feed_text("When are you open?")
    while not sink.audio:  # noqa: ASYNC110 - wait until the agent is audibly speaking
        await asyncio.sleep(0.01)
    await session.feed_text("Actually, can I book for Friday?")
    await finish(session)

    assert "interrupt" in sink.types()
    assert session.turns[0].interrupted and not session.turns[1].interrupted
    assert session.barge_in_ms and session.barge_in_ms[0] < 100
    state = await agent.graph.aget_state(agent._config)
    first_reply = state.values["messages"][1].content
    assert first_reply.endswith("[interrupted by caller]")
    assert "evening hours" not in first_reply  # never played, so not remembered


async def test_transfer_to_human_is_reported() -> None:
    session, sink, _ = make_session(
        [
            {"tool": "transfer_to_human", "args": {"reason": "tooth knocked out"}},
            "Connecting you now.",
        ]
    )
    await session.feed_text("My tooth got knocked out and it's bleeding")
    await finish(session)
    assert {"type": "transfer", "reason": "tooth knocked out"} in sink.events
    assert session.summary()["transferred"]


def test_booking_tool_rules() -> None:
    clinic = Clinic(today=TODAY)
    assert clinic.free_slots("2026-12-05") == []  # Saturday
    assert clinic.free_slots("2026-11-30") == []  # in the past
    assert "10:00" in clinic.free_slots("2026-12-03")


def test_websocket_text_call_end_to_end() -> None:
    def components():
        model = ScriptedChatModel(responses=["Hi, this is Ava. How can I help?"])
        return VoiceAgent(model, Clinic(today=TODAY)), ScriptedSTT([]), ToneTTS()

    client = TestClient(create_app(components))
    assert client.get("/healthz").json()["status"] == "ok"
    assert "VoiceForge" in client.get("/").text
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json() == {"type": "ready", "output_sample_rate": 16000}
        ws.send_text(json.dumps({"type": "text", "text": "hello"}))
        seen_audio = False
        while True:
            message = ws.receive()
            if message.get("bytes"):
                seen_audio = True
                continue
            event = json.loads(message["text"])
            if event["type"] == "metrics":
                break
        assert seen_audio
        ws.send_text(json.dumps({"type": "hangup"}))
        assert ws.receive_json()["type"] == "summary"
