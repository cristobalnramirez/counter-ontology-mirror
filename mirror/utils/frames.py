"""
Read one video frame at a given time, accurately.

Scene and comment-sheet times are frame timestamps taken during a sequential
decode (mirror/ingest/video.py). iPhone screen recordings have a variable frame
rate, and OpenCV's seek (by milliseconds or by frame number) lands seconds away
from the asked-for time on such files. ffmpeg's input seek (-ss before -i)
decodes forward from the previous keyframe to the exact timestamp, so it is used
whenever ffmpeg is on PATH (it already is for audio extraction). OpenCV's seek
is the fallback.
"""

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def read_frame_at(video_path: Path | str, t: float, timeout: float = 60.0) -> np.ndarray | None:
    """BGR frame shown at time t (seconds), or None when there is none."""
    t = max(0.0, float(t))
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{t:.3f}", "-i", str(video_path),
               "-frames:v", "1", "-f", "image2pipe", "-vcodec", "bmp", "-"]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=timeout)
            if r.returncode == 0 and r.stdout:
                frame = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    return frame
        except (OSError, subprocess.TimeoutExpired):
            pass
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None
