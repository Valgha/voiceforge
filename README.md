# VoiceForge

[![CI](https://github.com/Valgha/voiceforge/actions/workflows/ci.yml/badge.svg)](https://github.com/Valgha/voiceforge/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11+-blue)
![mypy](https://img.shields.io/badge/mypy-strict-brightgreen)

A **real-time voice AI agent** over WebSockets: streaming voice-activity detection → speech-to-text →
a **LangGraph** tool-calling agent → **sentence-streamed** text-to-speech, with **barge-in** (talk over the
agent and it stops within milliseconds) and per-turn latency telemetry.

The demo agent is *Ava*, a dental-clinic phone receptionist who checks availability, books and cancels
appointments, and transfers to a human for emergencies, all through tool calls against a per-call calendar.

## Why the architecture matters

In a voice conversation, the number that decides whether an agent feels human is **time from the end of the
caller's speech to the first audio back**. A naive pipeline waits for the full LLM reply and then synthesises
all of it. VoiceForge overlaps the stages: LLM tokens are cut into sentences as they stream, and each
sentence goes to TTS immediately while the next is still being generated.

| Pipeline | p50 first audio | p95 first audio |
|---|---|---|
| Sequential (full LLM reply → full TTS) | 1615 ms | 2364 ms |
| **VoiceForge (sentence-streamed)** | **1186 ms** | **1593 ms** |

**25% faster** to first audio, and the gap grows with reply length. Barge-in cancels playback in
**p50 3.5 ms** after speech onset. Provider latencies are simulated (STT 250 ms, LLM first token 400 ms
at 60 tokens/s, TTS first byte 200 ms) to isolate the architecture; see [bench/RESULTS.md](bench/RESULTS.md)
and rerun with `uv run python bench/latency.py`.

## Architecture

```mermaid
sequenceDiagram
    participant B as Browser (mic + speaker)
    participant S as CallSession
    participant V as EnergyVAD
    participant T as STT
    participant G as LangGraph agent
    participant Q as Sentence queue
    participant P as TTS
    B->>S: PCM16 16 kHz frames (WebSocket)
    S->>V: 20 ms frames
    V-->>S: speech_end (+ utterance audio)
    S->>T: transcribe
    T-->>S: "Can I come in Thursday?"
    S->>G: user turn (checkpointed thread)
    G->>G: tool call: check_availability
    loop tokens
        G-->>Q: first complete sentence
        Q->>P: synthesize sentence 1
        P-->>B: audio chunks (playback starts)
        G-->>Q: sentence 2 (generated while 1 plays)
    end
    Note over B,S: Caller talks over Ava
    V-->>S: speech_start
    S->>S: cancel LLM + TTS tasks
    S-->>B: {"type":"interrupt"} (flush playback)
    S->>G: rewrite last message to what was actually heard
```

| Piece | What it does | Code |
|---|---|---|
| **EnergyVAD** | Adaptive noise floor (calibrated on the first 200 ms), 60 ms onset debounce, 500 ms end-of-turn hangover, 200 ms pre-roll so the first syllable isn't clipped, 15 s safety cap | [`audio.py`](src/voiceforge/audio.py) |
| **SentenceBuffer** | Releases speakable sentences from a token stream; holds back "Dr." style abbreviations; splits run-on clauses at commas | [`text_stream.py`](src/voiceforge/text_stream.py) |
| **VoiceAgent** | LangGraph `StateGraph` (agent ⇄ ToolNode) with an in-memory checkpointer per call; voice-specific system prompt (short replies, spoken-style times) | [`agent.py`](src/voiceforge/agent.py) |
| **CallSession** | Producer (LLM → sentences) and consumer (sentences → TTS → socket) tasks in a `TaskGroup`; barge-in cancellation; per-turn metrics | [`session.py`](src/voiceforge/session.py) |
| **Server + client** | FastAPI WebSocket; browser client with an AudioWorklet that downsamples the mic to 16 kHz PCM16 and gapless playback that flushes on interrupt | [`server.py`](src/voiceforge/server.py), [`static/index.html`](src/voiceforge/static/index.html) |

### Barge-in done properly

Stopping audio is the easy half. The agent's **memory** must also reflect what the caller actually heard:
if Ava was cut off after her first sentence, the conversation state is rewritten to that sentence plus
`[interrupted by caller]`. Otherwise the model will later refer to things the caller never heard
("as I mentioned, we're open evenings…"). The test suite checks that unplayed sentences are dropped from
memory.

## Run it

```bash
uv sync
export OPENAI_API_KEY=sk-...        # STT (gpt-4o-mini-transcribe), LLM (gpt-4o-mini), TTS (gpt-4o-mini-tts)
uv run uvicorn voiceforge.server:app_from_env --factory --port 8000
# open http://localhost:8000, click "Start call" and talk (or type)
```

To route the LLM through [llm-gateway](https://github.com/Valgha/llm-gateway) for caching, rate limits and
provider fallback, set `VOICEFORGE_LLM_BASE_URL=http://localhost:8080/v1`, `VOICEFORGE_LLM_API_KEY` and
`VOICEFORGE_LLM_MODEL`.

Each turn reports `stt_ms`, `first_token_ms`, `first_audio_ms`, `total_ms` and the tools used. The browser
shows them live, and a per-call summary is logged when the call ends.

## Development

```bash
uv run pytest     # VAD on synthetic audio, sentence streaming, tool calls, barge-in + memory rewrite, WebSocket e2e
uv run ruff check . && uv run mypy src
```

The test suite and the benchmark use a scripted LangChain chat model that streams tokens and emits tool
calls like a real one, so CI needs no API keys.

## License

MIT
