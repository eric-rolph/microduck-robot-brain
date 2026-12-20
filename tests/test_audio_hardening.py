"""Deterministic unit & concurrency tests for Real-World Audio Hardening (Item 2.2):
- AcousticEchoGate (ref-counted & duration-based speaker-to-mic echo blanking + reverb hangover)
- ServoNoiseAdaptiveVAD (250-3600 Hz causal SOS bandpass, spectral ratio gating, quiet-only EMA)
- LiveAudioInteractionBus end-to-end echo blanking, mid-utterance buffer reset, WAV/TTS blanking,
  and multi-threaded stress verification.
"""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest
import scipy.io.wavfile as wavfile

from microduck_brain.audio import microduck_synth as synth
from microduck_brain.audio.live_audio_io import (
    AcousticEchoGate,
    LiveAudioInteractionBus,
    ServoNoiseAdaptiveVAD,
    VadFrameDecision,
    VerbalMissionProcessor,
)


class _FakeClock:
    """Deterministic monotonic clock for zero-sleep unit tests."""

    def __init__(self, start_s: float = 100.0) -> None:
        self._now = float(start_s)

    def __call__(self) -> float:
        return self._now

    def set(self, t_s: float) -> None:
        self._now = float(t_s)

    def advance(self, dt_s: float) -> float:
        self._now += float(dt_s)
        return self._now


def _sine_frame(freq_hz: float, amp: float, *, n: int = 800, sr: int = 16000, phase: float = 0.0) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t + phase)).astype(np.float32)


def _speech_formant_frame(amp: float = 0.14, *, n: int = 800, sr: int = 16000, frame_idx: int = 0) -> np.ndarray:
    """Multi-harmonic synthetic human speech-band signal concentrated in 600-1800 Hz."""
    t = (np.arange(n, dtype=np.float64) + frame_idx * n) / float(sr)
    sig = (
        0.55 * np.sin(2.0 * np.pi * 680.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 1180.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1680.0 * t)
    )
    sig = sig / max(float(np.sqrt(np.mean(sig * sig))), 1e-9) * amp
    return sig.astype(np.float32)


def test_acoustic_echo_gate_duration_blanking_and_hangover() -> None:
    """notify_playback blanks mic across full playback duration plus 250 ms reverb hangover."""
    gate = AcousticEchoGate(hangover_s=0.25)

    # Unmuted before any playback even at t=0.0
    assert gate.is_mic_muted(now_s=0.0) is False
    assert gate.remaining_mute_s(now_s=0.0) == 0.0
    assert gate.last_playback_end_s is None

    # Register a 0.35 s chirp starting at t=10.0 -> playback ends 10.35, hangover ends 10.60
    deadline = gate.notify_playback(0.35, now_s=10.0)
    assert deadline == pytest.approx(10.60)
    assert gate.last_playback_end_s == pytest.approx(10.35)

    # Muted throughout active playback
    assert gate.is_mic_muted(now_s=10.00) is True
    assert gate.is_mic_muted(now_s=10.20) is True
    assert gate.is_mic_muted(now_s=10.349) is True

    # Muted throughout hangover tail
    assert gate.is_mic_muted(now_s=10.35) is True
    assert gate.is_mic_muted(now_s=10.50) is True
    assert gate.is_mic_muted(now_s=10.599) is True
    assert gate.remaining_mute_s(now_s=10.50) == pytest.approx(0.10)

    # Cleanly unmuted once hangover expires
    assert gate.is_mic_muted(now_s=10.60) is False
    assert gate.is_mic_muted(now_s=10.61) is False
    assert gate.remaining_mute_s(now_s=10.61) == 0.0

    # Shorter overlapping notification MUST NOT shrink an earlier longer deadline
    gate.notify_playback(0.60, now_s=20.0)  # mute until 20.85
    gate.notify_playback(0.10, now_s=20.1)  # would end at 20.45 < 20.85
    assert gate.mute_until_s == pytest.approx(20.85)
    assert gate.is_mic_muted(now_s=20.84) is True
    assert gate.is_mic_muted(now_s=20.85) is False

    with pytest.raises(ValueError):
        AcousticEchoGate(hangover_s=-0.01)


def test_acoustic_echo_gate_refcounted_overlapping_playbacks_and_guard() -> None:
    """Overlapping ref-counted playbacks stay muted until ALL finish + hangover; guard is exception-safe."""
    clock = _FakeClock(50.0)
    gate = AcousticEchoGate(hangover_s=0.25, clock=clock)

    assert gate.begin_playback(now_s=50.0) == 1
    assert gate.begin_playback(now_s=50.1) == 2
    assert gate.active_playbacks == 2
    assert gate.is_mic_muted(now_s=50.1) is True
    assert gate.remaining_mute_s(now_s=50.1) == float("inf")

    # First playback ends -> second is STILL active, so mic stays muted indefinitely
    assert gate.end_playback(now_s=50.2) == 1
    assert gate.is_mic_muted(now_s=99.0) is True

    # Second playback ends at 50.6 -> hangover holds until 50.85
    assert gate.end_playback(now_s=50.6) == 0
    assert gate.active_playbacks == 0
    assert gate.is_mic_muted(now_s=50.84) is True
    assert gate.is_mic_muted(now_s=50.85) is False

    # Context manager `playback_guard(extra_hangover_s=...)` with injectable clock + exception safety
    clock.set(70.0)
    with pytest.raises(RuntimeError, match="speaker glitch"):
        with gate.playback_guard(extra_hangover_s=0.15):
            assert gate.active_playbacks == 1
            assert gate.is_mic_muted() is True
            clock.advance(0.40)  # t = 70.40
            raise RuntimeError("speaker glitch")

    # Ref-count cleanly released and 0.25 + 0.15 = 0.40 s hangover applied from 70.40 -> 70.80
    assert gate.active_playbacks == 0
    assert gate.is_mic_muted(now_s=70.79) is True
    assert gate.is_mic_muted(now_s=70.80) is False


def test_servo_noise_adaptive_vad_rejects_servo_whine_footsteps_and_calibrated_hiss() -> None:
    """Calibrated ServoNoiseAdaptiveVAD rejects 5 kHz PWM whine, 40 Hz thumps, & servo hiss while passing speech."""
    sr = 16000
    rng = np.random.default_rng(12345)
    vad = ServoNoiseAdaptiveVAD(
        min_speech_rms=0.014,
        snr_margin=2.8,
        min_speech_band_ratio=0.45,
    )

    # Synthetic Microduck idle background: broadband servo hiss + 5 kHz XL330 PWM whine + 60 Hz rumble
    bg_chunks = []
    for idx in range(20):
        t = (np.arange(800, dtype=np.float64) + idx * 800) / float(sr)
        chunk = (
            rng.normal(0.0, 0.022, size=800)
            + 0.10 * np.sin(2.0 * np.pi * 5000.0 * t)
            + 0.07 * np.sin(2.0 * np.pi * 60.0 * t)
        ).astype(np.float32)
        bg_chunks.append(chunk)

    calibrated_floor = vad.calibrate_noise_floor(bg_chunks, sample_rate=sr)
    assert calibrated_floor > 0.008
    assert vad.threshold_rms == pytest.approx(max(0.014, calibrated_floor * 2.8))

    # 1. Steady loud 5 kHz XL330 PWM whine -> MUST be rejected (out-of-band spectral ratio << 0.45)
    for k in range(5):
        whine = _sine_frame(5000.0, amp=0.25, n=800, sr=sr, phase=k * 0.3)
        dec = vad.process_frame(whine, sample_rate=sr)
        assert isinstance(dec, VadFrameDecision)
        assert dec.is_speech is False
        assert dec.dropped_for_echo is False
        assert dec.speech_band_ratio < 0.25

    # 2. Loud 40 Hz biped footstep thumps (steady + damped impact) -> MUST be rejected
    for k in range(5):
        t = np.arange(800, dtype=np.float64) / float(sr)
        thump = (0.30 * np.sin(2.0 * np.pi * 40.0 * t) * np.exp(-t / 0.04)).astype(np.float32)
        dec = vad.process_frame(thump, sample_rate=sr)
        assert dec.is_speech is False
        assert dec.speech_band_ratio < 0.15

    # Re-calibrate cleanly on steady broadband servo hiss and verify steady hiss is rejected
    hiss_chunks = [rng.normal(0.0, 0.028, size=800).astype(np.float32) for _ in range(20)]
    vad.calibrate_noise_floor(hiss_chunks, sample_rate=sr)
    for _ in range(10):
        hiss = rng.normal(0.0, 0.028, size=800).astype(np.float32)
        dec_hiss = vad.process_frame(hiss, sample_rate=sr)
        assert dec_hiss.is_speech is False

    # 3. Real 600-1800 Hz human speech above SNR margin -> cleanly detected & MUST NOT inflate noise_floor_rms!
    floor_before_speech = vad.noise_floor_rms
    for idx in range(25):
        # Mix human speech right on top of moderate servo hiss + 5 kHz PWM whine
        speech = _speech_formant_frame(amp=0.14, n=800, sr=sr, frame_idx=idx)
        mixed = speech + rng.normal(0.0, 0.015, size=800).astype(np.float32) + _sine_frame(5000.0, 0.06, n=800, sr=sr)
        dec_sp = vad.process_frame(mixed, sample_rate=sr)
        assert dec_sp.is_speech is True, f"Speech frame {idx} missed: {dec_sp}"
        assert dec_sp.speech_band_ratio >= 0.45
        assert dec_sp.speech_rms >= dec_sp.threshold_rms
    assert vad.noise_floor_rms == pytest.approx(floor_before_speech, abs=0.0), (
        "Human speech must NEVER inflate adaptive noise_floor_rms!"
    )

    # 4. Echo-muted frame drops cleanly without touching noise_floor_rms
    dec_echo = vad.process_frame(_speech_formant_frame(amp=0.30), sample_rate=sr, echo_muted=True)
    assert dec_echo.is_speech is False
    assert dec_echo.dropped_for_echo is True
    assert vad.noise_floor_rms == pytest.approx(floor_before_speech, abs=0.0)


def test_servo_noise_adaptive_vad_safe_fallbacks_and_edge_cases() -> None:
    """Empty chunks, 1-sample tiny chunks, NaN glitches, and low sample rates never crash."""
    vad = ServoNoiseAdaptiveVAD(min_speech_rms=0.014)

    dec_empty = vad.process_frame(np.array([], dtype=np.float32), sample_rate=16000)
    assert dec_empty.is_speech is False and dec_empty.full_rms == 0.0

    dec_tiny = vad.process_frame(np.array([0.05], dtype=np.float32), sample_rate=16000)
    assert isinstance(dec_tiny, VadFrameDecision)

    dec_nan = vad.process_frame(np.array([np.nan, np.inf, -np.inf, 0.01], dtype=np.float32), sample_rate=16000)
    assert np.isfinite(dec_nan.full_rms) and np.isfinite(dec_nan.speech_rms)

    # Low sample rate where 3600 Hz exceeds Nyquist (4000 Hz -> clamped) and ultra-low (500 Hz -> fallback)
    dec_4k = vad.process_frame(_sine_frame(800.0, 0.15, n=400, sr=4000), sample_rate=4000)
    assert dec_4k.is_speech is True

    dec_500 = vad.process_frame(_sine_frame(100.0, 0.15, n=100, sr=500), sample_rate=500)
    assert isinstance(dec_500, VadFrameDecision)


def test_live_audio_bus_chirp_echo_blanking_and_post_hangover_speech() -> None:
    """play_duck_chirp_async suppresses concurrent mic speech & resets partial buffers; speech passes after hangover."""
    clock = _FakeClock(100.0)
    proc = VerbalMissionProcessor(enable_asr=False)
    bus = LiveAudioInteractionBus(
        proc,
        sample_rate=16000,
        vad_rms_threshold=0.014,
        silence_hang_s=0.20,
        echo_hangover_s=0.25,
        clock=clock,
        enable_speaker_output=False,
    )

    # Calibrate on mild servo noise
    rng = np.random.default_rng(42)
    bus.calibrate_noise_floor([rng.normal(0.0, 0.010, size=800).astype(np.float32) for _ in range(10)])

    # Start a partial utterance BEFORE robot chirps so we verify mid-frame buffer reset!
    st_pre = bus.process_audio_frame(_speech_formant_frame(amp=0.14, frame_idx=0), now_s=100.0)
    assert st_pre["is_speech"] is True
    assert bus._in_speech is True and len(bus._speech_buf) == 1

    # Robot emits a self-chirp at t=100.05 -> registers chirp_dur + 0.25 s hangover immediately
    chirp_pcm = proc.synthesize_duck_chirp("greet")
    expected_chirp_dur_s = len(chirp_pcm) / float(synth.SR)
    assert expected_chirp_dur_s > 0.05

    clock.set(100.05)
    bus.play_duck_chirp_async("greet")
    assert bus.is_mic_muted() is True

    # Feed concurrent loud speech-band frames during chirp AND hangover -> ALL must be dropped!
    for step_dt in (0.01, expected_chirp_dur_s * 0.5, expected_chirp_dur_s + 0.05, expected_chirp_dur_s + 0.20):
        clock.set(100.05 + step_dt)
        st = bus.process_audio_frame(_speech_formant_frame(amp=0.25), now_s=clock())
        assert st["dropped_for_echo"] is True
        assert st["echo_muted"] is True
        assert st["is_speech"] is False
        assert st["clip_ready"] is False

    # Partial speech buffer must have been wiped and ZERO clips sent to ASR
    assert bus._in_speech is False
    assert bus._speech_buf == []
    assert bus._pcm_queue.empty() is True

    status_during = bus.audio_hardening_status()
    assert status_during["echo_muted"] is True
    assert status_during["frames_dropped_echo"] == 4

    # Advance strictly past chirp_dur + 0.25 s hangover -> mic unmutes cleanly!
    clock.set(100.05 + expected_chirp_dur_s + 0.26)
    status_after = bus.audio_hardening_status()
    assert status_after["echo_muted"] is False

    # Out-of-band servo whine & footstep thump are rejected and counted
    st_whine = bus.process_audio_frame(_sine_frame(5000.0, 0.22), now_s=clock.advance(0.05))
    st_thump = bus.process_audio_frame(_sine_frame(40.0, 0.25), now_s=clock.advance(0.05))
    assert st_whine["is_speech"] is False
    assert st_thump["is_speech"] is False
    assert bus.audio_hardening_status()["frames_rejected_servo_noise"] >= 2

    # Real human speech-band utterance passes VAD and emits a complete ASR clip after silence_hang_s
    for idx in range(6):
        st_sp = bus.process_audio_frame(_speech_formant_frame(amp=0.15, frame_idx=idx), now_s=clock.advance(0.05))
        assert st_sp["is_speech"] is True
        assert st_sp["dropped_for_echo"] is False

    emitted = False
    for _ in range(6):
        st_sil = bus.process_audio_frame(np.zeros(800, dtype=np.float32), now_s=clock.advance(0.05))
        if st_sil["clip_ready"]:
            emitted = True
            break
    assert emitted is True
    assert bus._pcm_queue.qsize() == 1
    clip = bus._pcm_queue.get_nowait()
    assert len(clip) >= 6 * 800


def test_live_audio_bus_wav_tts_and_headless_sounddevice_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WAV & TTS playback register accurate echo-blanking even when `sounddevice` is unavailable (headless)."""
    clock = _FakeClock(200.0)
    proc = VerbalMissionProcessor(enable_asr=False)
    # Block sounddevice import to prove headless RK3566 / CI path still blanks cleanly
    monkeypatch.setitem(sys.modules, "sounddevice", None)

    bus = LiveAudioInteractionBus(
        proc,
        sample_rate=16000,
        echo_hangover_s=0.25,
        clock=clock,
        enable_speaker_output=True,
    )

    wav_path = tmp_path / "duck_reply.wav"
    sr = 16000
    pcm_i16 = (0.3 * np.sin(2.0 * np.pi * 880.0 * np.arange(int(sr * 0.30)) / sr) * 32767.0).astype(np.int16)
    wavfile.write(str(wav_path), sr, pcm_i16)

    dur_s = bus.play_wav_async(wav_path, now_s=200.0)
    assert dur_s == pytest.approx(0.30)
    assert bus.is_mic_muted(now_s=200.10) is True
    assert bus.is_mic_muted(now_s=200.54) is True
    st_drop = bus.process_audio_frame(_speech_formant_frame(amp=0.20), now_s=200.40)
    assert st_drop["dropped_for_echo"] is True and st_drop["is_speech"] is False

    # Wait briefly for daemon worker to hit headless ImportError & exit its playback_guard cleanly
    deadline_wait = time.monotonic() + 1.0
    while bus.echo_gate.active_playbacks > 0 and time.monotonic() < deadline_wait:
        time.sleep(0.01)
    assert bus.echo_gate.active_playbacks == 0
    assert bus.is_mic_muted(now_s=200.56) is False

    # Explicit spoken TTS duration notification
    tts_deadline = bus.notify_tts_playback(0.45, now_s=300.0)
    assert tts_deadline == pytest.approx(300.70)
    assert bus.is_mic_muted(now_s=300.69) is True
    assert bus.is_mic_muted(now_s=300.70) is False


def test_audio_hardening_thread_safety_stress() -> None:
    """Concurrent playback notifications, ref-counted guards, mic frames, calibration, and telemetry stay race-free."""
    proc = VerbalMissionProcessor(enable_asr=False)
    bus = LiveAudioInteractionBus(
        proc,
        sample_rate=16000,
        echo_hangover_s=0.02,
        enable_speaker_output=False,
    )
    rng = np.random.default_rng(99)
    speech_frame = _speech_formant_frame(amp=0.14)
    whine_frame = _sine_frame(5000.0, amp=0.20)
    noise_frame = rng.normal(0.0, 0.012, size=800).astype(np.float32)

    errors: list[BaseException] = []
    stop_event = threading.Event()

    def _playback_worker(worker_id: int) -> None:
        try:
            for i in range(120):
                t = 500.0 + i * 0.01 + worker_id * 0.001
                if i % 3 == 0:
                    bus.play_duck_chirp_async("chirp", now_s=t)
                elif i % 3 == 1:
                    with bus.echo_gate.playback_guard(extra_hangover_s=0.01, now_s=t):
                        _ = bus.is_mic_muted(now_s=t)
                else:
                    bus.notify_tts_playback(0.03, now_s=t)
        except BaseException as exc:
            errors.append(exc)

    def _mic_worker(worker_id: int) -> None:
        try:
            frames = (speech_frame, whine_frame, noise_frame)
            for i in range(180):
                t = 500.0 + i * 0.008 + worker_id * 0.0005
                res = bus.process_audio_frame(frames[i % 3], now_s=t)
                assert "is_speech" in res and "dropped_for_echo" in res
        except BaseException as exc:
            errors.append(exc)

    def _telemetry_worker() -> None:
        try:
            i = 0
            while not stop_event.is_set() and i < 200:
                if i % 25 == 0:
                    bus.calibrate_noise_floor([noise_frame, noise_frame], sample_rate=16000)
                st = bus.audio_hardening_status(now_s=500.0 + i * 0.005)
                assert set(st.keys()) == {
                    "echo_muted",
                    "frames_dropped_echo",
                    "frames_rejected_servo_noise",
                    "noise_floor_rms",
                    "adaptive_threshold_rms",
                }
                i += 1
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_playback_worker, args=(0,)),
        threading.Thread(target=_playback_worker, args=(1,)),
        threading.Thread(target=_mic_worker, args=(0,)),
        threading.Thread(target=_mic_worker, args=(1,)),
        threading.Thread(target=_telemetry_worker),
    ]
    for th in threads:
        th.start()
    for th in threads[:4]:
        th.join(timeout=10.0)
        assert not th.is_alive(), "Deadlock detected in audio hardening stress test!"
    stop_event.set()
    threads[4].join(timeout=10.0)
    assert not threads[4].is_alive(), "Deadlock detected in telemetry stress thread!"

    assert errors == [], f"Thread-safety errors encountered: {errors}"
    assert bus.echo_gate.active_playbacks == 0
    final_status = bus.audio_hardening_status(now_s=9999.0)
    assert final_status["echo_muted"] is False
    assert final_status["frames_dropped_echo"] > 0
