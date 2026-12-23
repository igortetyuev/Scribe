import math

import numpy as np
import pytest

from scribe.stt.segmenter import (
    FRAME_BYTES,
    FRAME_MS,
    PREROLL_FRAMES,
    SAMPLE_RATE,
    Segmenter,
    SegmenterEvent,
)


def tone_pcm(duration_s: float, amplitude: int = 8000, freq: float = 440.0) -> bytes:
    count = round(duration_s * SAMPLE_RATE)
    times = np.arange(count, dtype=np.float64) / SAMPLE_RATE
    samples = np.round(amplitude * np.sin(2.0 * math.pi * freq * times)).astype("<i2")
    return samples.tobytes()


def silence_pcm(duration_s: float) -> bytes:
    return b"\x00\x00" * round(duration_s * SAMPLE_RATE)


def _events_of(events: list[SegmenterEvent], kind: str) -> list[SegmenterEvent]:
    return [event for event in events if event.type == kind]


def test_ten_seconds_silence_emits_no_events() -> None:
    segmenter = Segmenter()
    events = segmenter.feed(silence_pcm(10.0))
    assert events == []


def test_tone_gap_short_of_segment_silence_is_one_segment() -> None:
    segmenter = Segmenter()
    pcm = tone_pcm(1.0) + silence_pcm(0.5) + tone_pcm(1.0) + silence_pcm(0.7)
    events = segmenter.feed(pcm)
    assert len(_events_of(events, "speech_start")) == 1
    ends = _events_of(events, "segment_end")
    assert len(ends) == 1
    assert ends[0].reason == "silence"
    assert _events_of(events, "flush") == []


def test_gap_of_800ms_starts_two_segments_without_utterance_flush() -> None:
    segmenter = Segmenter()
    pcm = tone_pcm(1.0) + silence_pcm(0.8) + tone_pcm(1.0) + silence_pcm(0.7)
    events = segmenter.feed(pcm)
    assert len(_events_of(events, "speech_start")) == 2
    ends = _events_of(events, "segment_end")
    assert len(ends) == 2
    assert all(end.reason == "silence" for end in ends)
    assert _events_of(events, "flush") == []


def test_preroll_of_300ms_is_included_before_onset() -> None:
    segmenter = Segmenter()
    pcm = silence_pcm(0.5) + tone_pcm(1.0) + silence_pcm(0.7)
    events = segmenter.feed(pcm)
    starts = _events_of(events, "speech_start")
    assert len(starts) == 1
    start = starts[0]
    assert start.onset_sample == round(0.5 * SAMPLE_RATE)
    assert start.sample_start is not None
    assert start.sample_start == start.onset_sample - PREROLL_FRAMES * 320
    audio = _events_of(events, "audio")
    assert audio[0].sample_start == start.sample_start


def test_five_seconds_silence_flushes_within_sample_tolerance() -> None:
    segmenter = Segmenter(pause_s=5.0)
    pcm = tone_pcm(1.0) + silence_pcm(5.0)
    events = segmenter.feed(pcm)
    flushes = _events_of(events, "flush")
    assert len(flushes) == 1
    flush = flushes[0]
    assert flush.reason == "pause"
    expected_sample_end = round(6.0 * SAMPLE_RATE)
    tolerance_samples = round(0.020 * SAMPLE_RATE)
    assert flush.sample_end is not None
    assert abs(flush.sample_end - expected_sample_end) <= tolerance_samples
    assert flush.end_ms is not None
    assert abs(flush.end_ms - 6000.0) <= 20.0


def test_4900ms_silence_does_not_flush() -> None:
    segmenter = Segmenter(pause_s=5.0)
    pcm = tone_pcm(1.0) + silence_pcm(4.9)
    events = segmenter.feed(pcm)
    assert _events_of(events, "flush") == []


def test_continuous_tone_is_force_cut_at_25_seconds() -> None:
    segmenter = Segmenter(max_segment_s=25)
    events = segmenter.feed(tone_pcm(30.0))
    ends = _events_of(events, "segment_end")
    assert ends
    first = ends[0]
    assert first.reason == "max_segment_s"
    assert first.sample_end == 25 * SAMPLE_RATE
    assert first.end_ms == 25000.0
    first_audio = [
        event
        for event in _events_of(events, "audio")
        if event.segment_id == first.segment_id
    ]
    assert sum(len(event.pcm or b"") for event in first_audio) == 25 * 32000


@pytest.mark.parametrize("duration_s", [30.0, 60.0])
def test_forced_cuts_have_gapless_non_overlapping_audio_coverage(
    duration_s: float,
) -> None:
    segmenter = Segmenter(max_segment_s=25)
    pcm = tone_pcm(duration_s)
    events = segmenter.feed(pcm)
    audio = _events_of(events, "audio")
    ranges = sorted(
        (event.sample_start, event.sample_end)
        for event in audio
        if event.sample_start is not None and event.sample_end is not None
    )
    assert ranges
    cursor = ranges[0][0]
    assert cursor == 0
    for start, end in ranges:
        assert start == cursor
        assert end > start
        cursor = end
    expected_end = round(duration_s * SAMPLE_RATE)
    assert cursor == expected_end
    assert sum(len(event.pcm or b"") for event in audio) == len(pcm)
    forced = [
        event
        for event in _events_of(events, "segment_end")
        if event.reason == "max_segment_s"
    ]
    assert len(forced) == int(duration_s // 25.0)


def test_preroll_applies_normally_after_forced_cut_then_silence() -> None:
    segmenter = Segmenter(max_segment_s=25)
    pcm = tone_pcm(25.0) + silence_pcm(0.8) + tone_pcm(0.5) + silence_pcm(0.7)
    events = segmenter.feed(pcm)
    ends = _events_of(events, "segment_end")
    assert ends[0].reason == "max_segment_s"
    assert ends[0].sample_end == 25 * SAMPLE_RATE
    starts = _events_of(events, "speech_start")
    assert len(starts) == 2
    second = starts[1]
    assert second.onset_sample is not None
    assert second.sample_start == second.onset_sample - PREROLL_FRAMES * 320
    assert second.sample_start is not None
    assert second.sample_start > ends[0].sample_end


def test_sub_onset_click_well_before_pause_deadline_does_not_delay_flush() -> None:
    segmenter = Segmenter(pause_s=5.0)
    pcm = tone_pcm(1.0) + silence_pcm(4.0) + tone_pcm(0.02) + silence_pcm(1.0)
    events = segmenter.feed(pcm)
    flushes = _events_of(events, "flush")
    assert len(flushes) == 1
    assert flushes[0].reason == "pause"
    assert flushes[0].sample_end == 6 * SAMPLE_RATE
    assert flushes[0].end_ms == 6000.0


def test_sub_onset_click_straddling_deadline_does_not_postpone_flush() -> None:
    segmenter = Segmenter(pause_s=5.0)
    pcm = tone_pcm(1.0) + silence_pcm(4.98) + tone_pcm(0.02) + silence_pcm(0.2)
    events = segmenter.feed(pcm)
    flushes = _events_of(events, "flush")
    assert len(flushes) == 1
    assert flushes[0].reason == "pause"
    assert flushes[0].sample_end == 6 * SAMPLE_RATE + FRAME_BYTES // 2
    assert flushes[0].end_ms is not None
    assert abs(flushes[0].end_ms - 6000.0) <= 20.0


def test_confirmed_speech_before_deadline_continues_utterance() -> None:
    segmenter = Segmenter(pause_s=5.0)
    prefix = tone_pcm(1.0) + silence_pcm(4.9) + tone_pcm(0.1) + silence_pcm(4.9)
    events = segmenter.feed(prefix)
    assert _events_of(events, "flush") == []
    events = segmenter.feed(silence_pcm(0.2))
    flushes = _events_of(events, "flush")
    assert len(flushes) == 1
    assert flushes[0].reason == "pause"
    assert flushes[0].sample_end == 11 * SAMPLE_RATE


def test_long_speech_with_small_gaps_is_force_flushed_at_120_seconds() -> None:
    segmenter = Segmenter(pause_s=5.0, max_utterance_s=120)
    burst = tone_pcm(2.0) + silence_pcm(0.3)
    pcm = burst * 57  # 131.1 s, gaps below segment/utterance pause thresholds
    collected: list[SegmenterEvent] = []
    chunk_size = FRAME_BYTES * 10
    for offset in range(0, len(pcm), chunk_size):
        collected.extend(segmenter.feed(pcm[offset : offset + chunk_size]))
    flushes = _events_of(collected, "flush")
    assert len(flushes) == 1
    flush = flushes[0]
    assert flush.reason == "max_utterance_s"
    assert flush.sample_end is not None
    assert abs(flush.sample_end - 120 * SAMPLE_RATE) <= round(0.020 * SAMPLE_RATE)
    assert flush.end_ms is not None
    assert abs(flush.end_ms - 120000.0) <= 20.0


def test_bursty_frame_delivery_matches_steady_delivery() -> None:
    pcm = (
        tone_pcm(0.4)
        + silence_pcm(0.2)
        + tone_pcm(0.6)
        + silence_pcm(0.8)
        + tone_pcm(0.4)
        + silence_pcm(5.0)
    )

    steady_segmenter = Segmenter()
    steady: list[SegmenterEvent] = []
    for offset in range(0, len(pcm), FRAME_BYTES):
        steady.extend(steady_segmenter.feed(pcm[offset : offset + FRAME_BYTES]))

    bursty_segmenter = Segmenter()
    bursty: list[SegmenterEvent] = []
    pattern = [7, 1, 13, 3, 25, 2, 50, 1, 9, 100]
    offset = 0
    index = 0
    while offset < len(pcm):
        frames = pattern[index % len(pattern)]
        bursty.extend(bursty_segmenter.feed(pcm[offset : offset + frames * FRAME_BYTES]))
        offset += frames * FRAME_BYTES
        index += 1

    assert bursty == steady
    assert any(event.type == "segment_end" for event in steady)
    assert any(event.type == "flush" for event in steady)


@pytest.mark.parametrize(
    ("method", "reason"),
    [("pause", "pause"), ("stop", "stop"), ("disconnect", "disconnect")],
)
def test_pause_stop_disconnect_hooks_close_and_flush(method: str, reason: str) -> None:
    segmenter = Segmenter()
    initial = segmenter.feed(tone_pcm(0.3))
    assert any(event.type == "speech_start" for event in initial)
    events = getattr(segmenter, method)()
    types = [event.type for event in events]
    assert "segment_end" in types
    assert types[-1] == "flush"
    assert events[-1].reason == reason
    assert getattr(segmenter, method)() == []


def test_hooks_on_silence_emit_nothing() -> None:
    segmenter = Segmenter()
    assert segmenter.feed(silence_pcm(0.2)) == []
    assert segmenter.pause() == []
    assert segmenter.stop() == []
    assert segmenter.disconnect() == []


def test_feed_buffers_partial_frames() -> None:
    segmenter = Segmenter()
    pcm = tone_pcm(0.2) + silence_pcm(0.7)
    split = FRAME_BYTES // 2
    events = segmenter.feed(pcm[:split])
    assert events == []
    events = segmenter.feed(pcm[split:])
    assert any(event.type == "speech_start" for event in events)
    assert any(event.type == "segment_end" for event in events)
    assert FRAME_MS == 20


def test_event_timestamps_are_multiple_of_frame_duration() -> None:
    segmenter = Segmenter()
    events = segmenter.feed(tone_pcm(0.1))
    for event in events:
        if event.sample_end is not None:
            assert event.sample_end % 320 == 0
        if event.end_ms is not None:
            assert event.end_ms % FRAME_MS == 0
