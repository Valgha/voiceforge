"""Cut a token stream into speakable segments so TTS can start before the LLM finishes."""

from __future__ import annotations

import re

_BOUNDARY = re.compile(r"([.!?]+[\"')\]]*)(\s+)")
_SOFT = re.compile(r"([,;:—–-])(\s+)")  # noqa: RUF001 - dashes are intentional


class SentenceBuffer:
    """Accumulate LLM deltas and release complete sentences.

    Speaking sentence-by-sentence is what makes a voice agent feel responsive: time-to-first-
    audio becomes *LLM first sentence + TTS first byte* instead of *whole LLM answer + whole TTS*.
    Very long clauses are split at a comma once they exceed ``max_chars`` so one run-on sentence
    can't stall playback. Abbreviation-like boundaries ("Dr. Smith") are held back until the
    segment reaches ``min_chars``.
    """

    def __init__(self, min_chars: int = 12, max_chars: int = 160) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buf = ""

    def push(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            segment = self._next_segment()
            if segment is None:
                return out
            out.append(segment)

    def _next_segment(self) -> str | None:
        for match in _BOUNDARY.finditer(self._buf):
            end = match.end(1)
            if end >= self.min_chars:
                return self._take(end, match.end())
        if len(self._buf) > self.max_chars:
            soft = [m for m in _SOFT.finditer(self._buf) if m.end(1) >= self.min_chars]
            if soft:
                return self._take(soft[-1].end(1), soft[-1].end())
        return None

    def _take(self, end: int, consumed: int) -> str:
        segment = self._buf[:end].strip()
        self._buf = self._buf[consumed:]
        return segment

    def flush(self) -> str:
        rest, self._buf = self._buf.strip(), ""
        return rest
