"""Tests for NumPy DSP noise-clearing filter, far-field normalization, and VoiceListener sensitivity/2.5s wait."""

import math
import numpy as np

from tuffy.voice.dsp import HighPassFilter, clean_and_normalize_speech, compute_rms
from tuffy.voice.stt import SAMPLE_RATE, VoiceListener


def test_high_pass_filter_strips_low_frequency_fan_hum():
    hpf = HighPassFilter(cutoff_hz=120.0, sample_rate=SAMPLE_RATE)
    t = np.arange(SAMPLE_RATE // 2, dtype=np.float32) / SAMPLE_RATE

    # 50 Hz AC / laptop fan rumble
    hum = 0.25 * np.sin(2.0 * math.pi * 50.0 * t)
    hum_out = hpf.process(hum)
    assert compute_rms(hum_out) < compute_rms(hum) * 0.55

    # 1000 Hz human voice band passes through cleanly
    hpf.reset()
    voice = 0.25 * np.sin(2.0 * math.pi * 1000.0 * t)
    voice_out = hpf.process(voice)
    assert compute_rms(voice_out) > compute_rms(voice) * 0.90


def test_clean_and_normalize_suppresses_background_and_boosts_far_voice():
    rng = np.random.default_rng(42)
    n_quiet = SAMPLE_RATE // 2   # 0.5s room noise
    n_voice = SAMPLE_RATE // 2   # 0.5s quiet far-away speech

    bg_noise = rng.normal(0.0, 0.004, size=n_quiet).astype(np.float32)
    t = np.arange(n_voice, dtype=np.float32) / SAMPLE_RATE
    far_speech = (0.025 * np.sin(2.0 * math.pi * 650.0 * t)).astype(np.float32) + rng.normal(
        0.0, 0.003, size=n_voice
    ).astype(np.float32)

    combined = np.concatenate([bg_noise, far_speech])
    pcm_bytes = clean_and_normalize_speech(combined, noise_floor_rms=0.0045, sample_rate=SAMPLE_RATE)
    assert len(pcm_bytes) == combined.size * 2

    out = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32767.0
    quiet_rms = compute_rms(out[:n_quiet])
    speech_rms = compute_rms(out[n_quiet:])

    # Far-away speech should be boosted clearly above 0.20 while gated background stays quiet
    assert speech_rms > 0.20
    assert speech_rms > quiet_rms * 8.0


def test_voice_listener_defaults_wait_2_5_seconds_and_adjusts_sensitivity():
    vl = VoiceListener(wake_word="tuffy", energy_threshold=90, post_speech_silence=2.5)
    assert vl.post_speech_silence == 2.5

    vl.set_sensitivity(50)
    assert vl._snr_mult < 2.0

    vl.set_sensitivity(260)
    assert vl._snr_mult > 3.0

    vl.set_post_speech_silence(3.0)
    assert vl.post_speech_silence == 3.0
