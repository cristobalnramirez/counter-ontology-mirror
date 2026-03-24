"""
Shared audio extraction primitives.

Centralized ffmpeg checks, WAV extraction, loading, and slicing
used by both transcribe.py and audio_id.py.
"""

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
from rich.console import Console

console = Console()


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available on the system."""
    if shutil.which("ffmpeg") is None:
        console.print(
            "[bold red]ffmpeg not found.[/bold red]\n"
            "  Install it:\n"
            "    macOS:   brew install ffmpeg\n"
            "    Ubuntu:  sudo apt install ffmpeg\n"
            "    Windows: https://ffmpeg.org/download.html\n"
            "  Then retry."
        )
        return False
    return True


def ensure_session_audio(video_path: Path, output_dir: Path) -> Path:
    """Extract session audio as 16kHz mono WAV, or return existing.

    Derives the WAV filename from the video stem. If the WAV already
    exists, returns it immediately. Otherwise extracts via ffmpeg.

    Args:
        video_path: Path to source video file.
        output_dir: Directory for output .wav files.

    Returns:
        Path to the WAV file.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wav_path = output_dir / f"{video_path.stem}.wav"
    if wav_path.exists():
        return wav_path

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",                    # no video
        "-acodec", "pcm_s16le",   # 16-bit PCM
        "-ar", "16000",           # 16kHz sample rate
        "-ac", "1",               # mono
        str(wav_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[:500]}")

    return wav_path


def load_session_audio(wav_path: Path) -> np.ndarray:
    """Load entire WAV file into float32 numpy array.

    Returns:
        float32 array normalized to [-1.0, 1.0].
    """
    wav_path = Path(wav_path)
    with wave.open(str(wav_path), "rb") as wf:
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio


def slice_reel_audio(full_audio: np.ndarray, start_sec: float, end_sec: float,
                     sample_rate: int = 16000) -> np.ndarray:
    """Extract a time slice from a full audio array.

    Args:
        full_audio: The complete session audio as float32 array.
        start_sec: Start time in seconds.
        end_sec: End time in seconds.
        sample_rate: Audio sample rate (default 16000).

    Returns:
        Audio slice as float32 numpy array.
    """
    start_sample = int(start_sec * sample_rate)
    end_sample = int(end_sec * sample_rate)
    end_sample = min(end_sample, len(full_audio))

    if start_sample >= end_sample:
        return np.array([], dtype=np.float32)

    return full_audio[start_sample:end_sample]
