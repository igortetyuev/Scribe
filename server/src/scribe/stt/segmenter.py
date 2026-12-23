"""Pure PCM16 segmentation and adaptive-energy VAD state machine.

All timing is derived from the PCM sample/frame count, never from wall-clock
time or delivery timing. Audio is held transiently in memory only and is
never logged or persisted.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * BYTES_PER_SAMPLE
PREROLL_MS = 300
PREROLL_FRAMES = PREROLL_MS // FRAME_MS
PREROLL_SAMPLES = PREROLL_FRAMES * FRAME_SAMPLES
ONSET_FRAMES = 3
RING_MAX_FRAMES = PREROLL_FRAMES + ONSET_FRAMES

DEFAULT_ABS_MIN_RMS = 100.0
DEFAULT_NOISE_FLOOR_MULTIPLIER = 3.0
DEFAULT_NOISE_FLOOR_ALPHA = 0.05

EventType = Literal["speech_start", "audio", "segment_end", "flush"]


@dataclass(frozen=True, slots=True)
class SegmenterEvent:
    type: EventType
    segment_id: int | None = None
    sample_start: int | None = None
    sample_end: int | None = None
    start_ms: float | None = None
    end_ms: float | None = None
    onset_sample: int | None = None
    onset_ms: float | None = None
    pcm: bytes | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class _Frame:
    index: int
    sample_start: int
    sample_end: int
    pcm: bytes


@dataclass(slots=True)
class _ActiveSegment:
    segment_id: int
    start_sample: int
    onset_sample: int
    silence_frames: int = 0


def _ms(samples: int) -> float:
    return samples * 1000.0 / SAMPLE_RATE


def _frame_rms(frame: bytes) -> float:
    samples = np.frombuffer(frame, dtype="<i2").astype(np.float64)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


class Segmenter:
    """Deterministic speech segmenter and utterance pause detector."""

    def __init__(
        self,
        *,
        pause_s: float = 5.0,
        segment_silence_ms: int = 700,
        max_segment_s: int = 25,
        max_utterance_s: int = 120,
        abs_min_rms: float = DEFAULT_ABS_MIN_RMS,
        noise_floor_multiplier: float = DEFAULT_NOISE_FLOOR_MULTIPLIER,
        noise_floor_alpha: float = DEFAULT_NOISE_FLOOR_ALPHA,
    ) -> None:
        if pause_s <= 0:
            raise ValueError("pause_s must be positive")
        if segment_silence_ms < 0:
            raise ValueError("segment_silence_ms must be non-negative")
        if max_segment_s <= 0:
            raise ValueError("max_segment_s must be positive")
        if max_utterance_s <= 0:
            raise ValueError("max_utterance_s must be positive")
        self._pause_samples = pause_s * SAMPLE_RATE
        self._segment_silence_ms = segment_silence_ms
        self._max_segment_samples = max_segment_s * SAMPLE_RATE
        self._max_utterance_samples = max_utterance_s * SAMPLE_RATE
        self._abs_min_rms = abs_min_rms
        self._noise_floor_multiplier = noise_floor_multiplier
        self._noise_floor_alpha = noise_floor_alpha

        self._pcm_buffer = bytearray()
        self._frame_count = 0
        self._noise_floor = 0.0
        self._consecutive_speech = 0
        self._preroll: deque[_Frame] = deque(maxlen=RING_MAX_FRAMES)
        self._active: _ActiveSegment | None = None
        self._continuation_boundary_sample: int | None = None
        self._next_segment_id = 1
        self._utterance_active = False
        self._utterance_start_sample: int | None = None
        self._last_speech_end_sample: int | None = None

    @property
    def processed_samples(self) -> int:
        return self._frame_count * FRAME_SAMPLES

    def feed(self, pcm: bytes) -> list[SegmenterEvent]:
        """Consume arbitrary PCM byte chunks and return all resulting events."""
        if not pcm:
            return []
        self._pcm_buffer.extend(pcm)
        events: list[SegmenterEvent] = []
        while len(self._pcm_buffer) >= FRAME_BYTES:
            frame = bytes(self._pcm_buffer[:FRAME_BYTES])
            del self._pcm_buffer[:FRAME_BYTES]
            events.extend(self._process_frame(frame))
        return events

    def pause(self) -> list[SegmenterEvent]:
        return self._end_utterance("pause")

    def stop(self) -> list[SegmenterEvent]:
        return self._end_utterance("stop")

    def disconnect(self) -> list[SegmenterEvent]:
        return self._end_utterance("disconnect")

    def flush(self, reason: str = "manual") -> list[SegmenterEvent]:
        return self._end_utterance(reason)

    def _end_utterance(self, reason: str) -> list[SegmenterEvent]:
        events: list[SegmenterEvent] = []
        end_sample = self.processed_samples
        if self._utterance_active or self._active is not None:
            self._flush_utterance(events, sample_end=end_sample, reason=reason)
        else:
            self._consecutive_speech = 0
            self._preroll.clear()
            self._continuation_boundary_sample = None
        self._pcm_buffer.clear()
        return events

    def _process_frame(self, frame_bytes: bytes) -> list[SegmenterEvent]:
        frame_index = self._frame_count
        self._frame_count += 1
        sample_start = frame_index * FRAME_SAMPLES
        sample_end = sample_start + FRAME_SAMPLES

        rms = _frame_rms(frame_bytes)
        threshold = max(
            self._abs_min_rms,
            self._noise_floor * self._noise_floor_multiplier,
        )
        is_speech = rms > threshold
        if not is_speech:
            self._noise_floor += self._noise_floor_alpha * (rms - self._noise_floor)

        frame = _Frame(
            index=frame_index,
            sample_start=sample_start,
            sample_end=sample_end,
            pcm=frame_bytes,
        )
        self._preroll.append(frame)
        events: list[SegmenterEvent] = []

        if self._active is None:
            if is_speech:
                self._consecutive_speech += 1
            else:
                self._consecutive_speech = 0
            if self._consecutive_speech >= ONSET_FRAMES:
                onset_frame_index = frame_index - (ONSET_FRAMES - 1)
                onset_sample = onset_frame_index * FRAME_SAMPLES
                segment_start = max(0, onset_sample - PREROLL_SAMPLES)
                if self._continuation_boundary_sample is not None:
                    segment_start = max(segment_start, self._continuation_boundary_sample)
                    self._continuation_boundary_sample = None
                buffered = [
                    item for item in self._preroll if item.sample_start >= segment_start
                ]
                segment_id = self._next_segment_id
                self._next_segment_id += 1
                self._active = _ActiveSegment(
                    segment_id=segment_id,
                    start_sample=segment_start,
                    onset_sample=onset_sample,
                )
                if not self._utterance_active:
                    self._utterance_active = True
                    self._utterance_start_sample = onset_sample
                self._last_speech_end_sample = sample_end
                events.append(
                    SegmenterEvent(
                        type="speech_start",
                        segment_id=segment_id,
                        sample_start=segment_start,
                        sample_end=sample_end,
                        start_ms=_ms(segment_start),
                        end_ms=_ms(sample_end),
                        onset_sample=onset_sample,
                        onset_ms=_ms(onset_sample),
                    )
                )
                for item in buffered:
                    events.append(self._audio_event(segment_id, item))
                self._consecutive_speech = 0
        else:
            active = self._active
            if is_speech:
                active.silence_frames = 0
                self._last_speech_end_sample = sample_end
            else:
                active.silence_frames += 1
            events.append(self._audio_event(active.segment_id, frame))

            end_reason: str | None = None
            if active.silence_frames * FRAME_MS >= self._segment_silence_ms:
                end_reason = "silence"
            elif sample_end - active.start_sample >= self._max_segment_samples:
                end_reason = "max_segment_s"
            if end_reason is not None:
                self._finish_segment(events, end_sample=sample_end, reason=end_reason)
                self._consecutive_speech = 0

        if self._utterance_active:
            if (
                self._utterance_start_sample is not None
                and sample_end - self._utterance_start_sample >= self._max_utterance_samples
            ):
                self._flush_utterance(events, sample_end=sample_end, reason="max_utterance_s")
            elif (
                not is_speech
                and self._last_speech_end_sample is not None
                and sample_end - self._last_speech_end_sample >= self._pause_samples
            ):
                self._flush_utterance(events, sample_end=sample_end, reason="pause")
        return events

    def _audio_event(self, segment_id: int, frame: _Frame) -> SegmenterEvent:
        return SegmenterEvent(
            type="audio",
            segment_id=segment_id,
            sample_start=frame.sample_start,
            sample_end=frame.sample_end,
            start_ms=_ms(frame.sample_start),
            end_ms=_ms(frame.sample_end),
            pcm=frame.pcm,
        )

    def _finish_segment(
        self,
        events: list[SegmenterEvent],
        *,
        end_sample: int,
        reason: str,
    ) -> None:
        active = self._active
        if active is None:
            return
        events.append(
            SegmenterEvent(
                type="segment_end",
                segment_id=active.segment_id,
                sample_start=active.start_sample,
                sample_end=end_sample,
                start_ms=_ms(active.start_sample),
                end_ms=_ms(end_sample),
                onset_sample=active.onset_sample,
                onset_ms=_ms(active.onset_sample),
                reason=reason,
            )
        )
        if reason == "max_segment_s":
            self._continuation_boundary_sample = end_sample
        self._active = None

    def _flush_utterance(
        self,
        events: list[SegmenterEvent],
        *,
        sample_end: int,
        reason: str,
    ) -> None:
        if self._active is not None:
            self._finish_segment(events, end_sample=sample_end, reason=reason)
        if self._utterance_active:
            start_sample = self._utterance_start_sample
            if start_sample is None:
                start_sample = sample_end
            events.append(
                SegmenterEvent(
                    type="flush",
                    sample_start=start_sample,
                    sample_end=sample_end,
                    start_ms=_ms(start_sample),
                    end_ms=_ms(sample_end),
                    reason=reason,
                )
            )
        self._utterance_active = False
        self._utterance_start_sample = None
        self._last_speech_end_sample = None
        self._continuation_boundary_sample = None
        self._consecutive_speech = 0
        self._preroll.clear()
