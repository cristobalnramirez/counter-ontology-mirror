"""Tests for audio mood classification: rules, mood vector, normalization."""

from mirror.enrich.audio_mood import (
    classify_audio_type,
    classify_mood,
    build_mood_vector,
)


# --- classify_audio_type ---

def test_audio_type_silence():
    features = {
        "rms_energy": 0.02, "zero_crossing_rate": 0.01,
        "spectral_centroid": 500, "tempo_bpm": None, "tempo_confident": False,
    }
    assert classify_audio_type(features) == "silence"


def test_audio_type_speech_only():
    features = {
        "rms_energy": 0.3, "zero_crossing_rate": 0.12,
        "spectral_centroid": 2500, "tempo_bpm": None, "tempo_confident": False,
    }
    assert classify_audio_type(features) == "speech_only"


def test_audio_type_music_only():
    features = {
        "rms_energy": 0.4, "zero_crossing_rate": 0.04,
        "spectral_centroid": 2000, "tempo_bpm": 120.0, "tempo_confident": True,
    }
    assert classify_audio_type(features) == "music_only"


def test_audio_type_speech_over_music():
    features = {
        "rms_energy": 0.4, "zero_crossing_rate": 0.10,
        "spectral_centroid": 3500, "tempo_bpm": 110.0, "tempo_confident": True,
    }
    assert classify_audio_type(features) == "speech_over_music"


def test_audio_type_asmr_ambient():
    features = {
        "rms_energy": 0.10, "zero_crossing_rate": 0.03,
        "spectral_centroid": 1000, "tempo_bpm": None, "tempo_confident": False,
    }
    assert classify_audio_type(features) == "asmr_ambient"


def test_audio_type_hype_loud_high_tempo():
    features = {
        "rms_energy": 0.8, "zero_crossing_rate": 0.05,
        "spectral_centroid": 3000, "tempo_bpm": 140.0, "tempo_confident": True,
    }
    assert classify_audio_type(features) == "hype_loud"


def test_audio_type_hype_loud_high_centroid():
    features = {
        "rms_energy": 0.75, "zero_crossing_rate": 0.05,
        "spectral_centroid": 4500, "tempo_bpm": 90.0, "tempo_confident": True,
    }
    assert classify_audio_type(features) == "hype_loud"


def test_audio_type_fallback_with_tempo():
    """When tempo is confident but no other strong signal, defaults to music."""
    features = {
        "rms_energy": 0.3, "zero_crossing_rate": 0.05,
        "spectral_centroid": 3500, "tempo_bpm": 100.0, "tempo_confident": True,
    }
    assert classify_audio_type(features) == "music_only"


def test_audio_type_fallback_no_tempo():
    """When ZCR is moderate and no confident tempo."""
    features = {
        "rms_energy": 0.3, "zero_crossing_rate": 0.07,
        "spectral_centroid": 3500, "tempo_bpm": None, "tempo_confident": False,
    }
    assert classify_audio_type(features) == "speech_only"


# --- classify_mood ---

def test_mood_ambient():
    features = {
        "rms_energy": 0.15, "spectral_centroid": 1000,
        "tempo_bpm": None, "tempo_confident": False,
    }
    assert classify_mood(features) == "ambient"


def test_mood_melancholic():
    features = {
        "rms_energy": 0.25, "spectral_centroid": 2000,
        "tempo_bpm": 80.0, "tempo_confident": True,
    }
    assert classify_mood(features) == "melancholic"


def test_mood_chill():
    features = {
        "rms_energy": 0.35, "spectral_centroid": 3000,
        "tempo_bpm": 80.0, "tempo_confident": True,
    }
    assert classify_mood(features) == "chill"


def test_mood_chill_no_tempo():
    features = {
        "rms_energy": 0.35, "spectral_centroid": 3000,
        "tempo_bpm": None, "tempo_confident": False,
    }
    assert classify_mood(features) == "chill"


def test_mood_aggressive():
    features = {
        "rms_energy": 0.7, "spectral_centroid": 4000,
        "tempo_bpm": 150.0, "tempo_confident": True,
    }
    assert classify_mood(features) == "aggressive"


def test_mood_hype():
    features = {
        "rms_energy": 0.6, "spectral_centroid": 3000,
        "tempo_bpm": 130.0, "tempo_confident": True,
    }
    assert classify_mood(features) == "hype"


def test_mood_upbeat():
    features = {
        "rms_energy": 0.45, "spectral_centroid": 2500,
        "tempo_bpm": 110.0, "tempo_confident": True,
    }
    assert classify_mood(features) == "upbeat"


def test_mood_neutral_fallback():
    """When no rule matches clearly."""
    features = {
        "rms_energy": 0.5, "spectral_centroid": 3000,
        "tempo_bpm": 95.0, "tempo_confident": True,
    }
    assert classify_mood(features) == "neutral"


# --- build_mood_vector ---

def test_mood_vector_length():
    features = {
        "rms_energy": 0.5, "zero_crossing_rate": 0.08,
        "spectral_centroid": 2000.0, "spectral_rolloff": 4000.0,
        "spectral_flatness": 0.3, "tempo_bpm": 120.0, "tempo_confident": True,
    }
    vec = build_mood_vector(features, 0.5)
    assert len(vec) == 6


def test_mood_vector_energy_passthrough():
    features = {
        "rms_energy": 0.5, "zero_crossing_rate": 0.08,
        "spectral_centroid": 2000.0, "spectral_rolloff": 4000.0,
        "spectral_flatness": 0.3, "tempo_bpm": 120.0, "tempo_confident": True,
    }
    vec = build_mood_vector(features, 0.75)
    assert vec[0] == 0.75  # normalized energy passed through


def test_mood_vector_no_confident_tempo():
    """When tempo is not confident, tempo_norm should be 0."""
    features = {
        "rms_energy": 0.5, "zero_crossing_rate": 0.08,
        "spectral_centroid": 2000.0, "spectral_rolloff": 4000.0,
        "spectral_flatness": 0.3, "tempo_bpm": 120.0, "tempo_confident": False,
    }
    vec = build_mood_vector(features, 0.5)
    assert vec[4] == 0.0  # tempo_norm = 0 when not confident


def test_mood_vector_tempo_normalized():
    features = {
        "rms_energy": 0.5, "zero_crossing_rate": 0.08,
        "spectral_centroid": 2000.0, "spectral_rolloff": 4000.0,
        "spectral_flatness": 0.3, "tempo_bpm": 100.0, "tempo_confident": True,
    }
    vec = build_mood_vector(features, 0.5)
    assert vec[4] == 0.5  # 100 / 200 = 0.5


def test_mood_vector_capped_at_1():
    """Values should be capped at 1.0."""
    features = {
        "rms_energy": 0.5, "zero_crossing_rate": 0.5,  # Very high ZCR
        "spectral_centroid": 20000.0,  # Very high centroid
        "spectral_rolloff": 20000.0,
        "spectral_flatness": 0.9, "tempo_bpm": 300.0, "tempo_confident": True,
    }
    vec = build_mood_vector(features, 1.0)
    for v in vec:
        assert v <= 1.0


def test_mood_vector_spectral_flatness():
    """Spectral flatness passes through directly."""
    features = {
        "rms_energy": 0.5, "zero_crossing_rate": 0.08,
        "spectral_centroid": 2000.0, "spectral_rolloff": 4000.0,
        "spectral_flatness": 0.42, "tempo_bpm": 120.0, "tempo_confident": True,
    }
    vec = build_mood_vector(features, 0.5)
    assert vec[5] == 0.42


# --- Edge cases ---

def test_silence_is_ambient_mood():
    """Silent audio should classify as ambient mood."""
    features = {
        "rms_energy": 0.02, "spectral_centroid": 500,
        "tempo_bpm": None, "tempo_confident": False,
    }
    assert classify_mood(features) == "ambient"


def test_zero_energy_is_silence():
    features = {
        "rms_energy": 0.0, "zero_crossing_rate": 0.0,
        "spectral_centroid": 0, "tempo_bpm": None, "tempo_confident": False,
    }
    assert classify_audio_type(features) == "silence"
