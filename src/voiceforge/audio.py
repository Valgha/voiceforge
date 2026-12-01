"""PCM16 helpers and a streaming energy-based voice activity detector."""

from __future__ import annotations

import io
import wave
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum

import numpy as np

SAMPLE_RATE = 16_000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 320
FRAME_BYTES = FRAME_SAMPLES * 2  # PCM16 mono


def frame_rms_db(frame: bytes) -> float:
    samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
    return float(20 * np.log10(max(rms, 1e-6)))


def to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def tone(
    seconds: float, freq: float = 220.0, amplitude: float = 0.3, rate: int = SAMPLE_RATE
) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * freq * t) * amplitude * 32767).astype(np.int16).tobytes()


def silence(seconds: float, rate: int = SAMPLE_RATE, noise: float = 0.0, seed: int = 0) -> bytes:
    n = int(seconds * rate)
    if not noise:
        return bytes(2 * n)
    rng = np.random.default_rng(seed)
    return (rng.normal(0, noise, n) * 32767).astype(np.int16).tobytes()


def frames(pcm: bytes) -> Iterator[bytes]:
    for i in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES):
        yield pcm[i : i + FRAME_BYTES]


class VADEvent(Enum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


@dataclass
class VADResult:
    event: VADEvent
    audio: bytes = b""  # the full utterance, only on SPEECH_END


class EnergyVAD:
    """Adaptive-threshold VAD with onset debounce, hangover and pre-roll.

    * The noise floor tracks quiet frames with an exponential moving average, so the detector
      adapts to a noisy room instead of using a fixed dB threshold.
    * ``start_frames`` consecutive loud frames are needed to declare speech (ignores clicks).
    * ``hangover_frames`` of quiet end an utterance: this is the end-of-turn delay, the
      main latency/accuracy trade-off in a voice agent (too short cuts users off mid-pause).
    * ``preroll_frames`` of audio before the onset are kept so the first syllable isn't lost.
    """

    def __init__(
        self,
        margin_db: float = 12.0,
        start_frames: int = 3,
        hangover_frames: int = 25,
        preroll_frames: int = 10,
        floor_db: float = -60.0,
        floor_alpha: float = 0.05,
        calibration_frames: int = 10,
        max_utterance_frames: int = 750,
    ) -> None:
        self.margin_db = margin_db
        self.start_frames = start_frames
        self.hangover_frames = hangover_frames
        self.noise_floor_db = floor_db
        self._floor_alpha = floor_alpha
        # The first frames of a call are assumed to be room tone: they set the noise floor and
        # can't trigger speech, so a noisy line doesn't start with a phantom utterance.
        self._calibration_left = calibration_frames
        self._calibration: list[float] = []
        # Hard cap (15 s) so continuous noise can never hold a turn open forever.
        self.max_utterance_frames = max_utterance_frames
        self._preroll: deque[bytes] = deque(maxlen=preroll_frames)
        self._utterance: list[bytes] = []
        self._loud_run = 0
        self._quiet_run = 0
        self.in_speech = False

    @property
    def end_of_turn_ms(self) -> int:
        return self.hangover_frames * FRAME_MS

    def process(self, frame: bytes) -> VADResult | None:
        level = frame_rms_db(frame)
        if self._calibration_left > 0:
            self._calibration_left -= 1
            self._calibration.append(level)
            self.noise_floor_db = float(np.median(self._calibration))
            self._preroll.append(frame)
            return None
        loud = level > self.noise_floor_db + self.margin_db
        if not loud and not self.in_speech:
            self.noise_floor_db += self._floor_alpha * (level - self.noise_floor_db)

        if not self.in_speech:
            self._preroll.append(frame)
            self._loud_run = self._loud_run + 1 if loud else 0
            if self._loud_run >= self.start_frames:
                self.in_speech = True
                self._quiet_run = 0
                self._utterance = list(self._preroll)
                self._preroll.clear()
                return VADResult(VADEvent.SPEECH_START)
            return None

        self._utterance.append(frame)
        self._quiet_run = 0 if loud else self._quiet_run + 1
        too_long = len(self._utterance) >= self.max_utterance_frames
        if self._quiet_run >= self.hangover_frames or too_long:
            self.in_speech = False
            self._loud_run = 0
            # Drop the trailing silence that only served to detect the end of turn.
            keep = len(self._utterance) - self._quiet_run
            audio = b"".join(self._utterance[:keep])
            self._utterance = []
            if too_long:
                # Whatever kept us "in speech" is probably the new background level.
                self.noise_floor_db = max(self.noise_floor_db, level - self.margin_db / 2)
            return VADResult(VADEvent.SPEECH_END, audio)
        return None
