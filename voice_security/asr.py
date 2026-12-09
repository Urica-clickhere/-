import os
import shutil
import subprocess
from pathlib import Path
from threading import Lock

import numpy as np


class Unavailable(Exception):
    pass


class InvalidAudio(Exception):
    pass


class LocalASR:
    def __init__(self):
        self.model = None
        self.lock = Lock()

    def transcribe(self, pcm):
        with self.lock:
            if self.model is None:
                path = os.getenv("ASR_MODEL_DIR")
                if not path or not Path(path).is_dir():
                    raise Unavailable("ASR_MODEL_DIR must point to a local model")
                try:
                    from faster_whisper import WhisperModel
                    self.model = WhisperModel(path, device="cpu", compute_type="int8",
                                              local_files_only=True, cpu_threads=4)
                except (ImportError, OSError, ValueError, RuntimeError) as exc:
                    raise Unavailable("local ASR model could not be loaded") from exc
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            segments, _ = self.model.transcribe(samples, language="zh", beam_size=3,
                                                condition_on_previous_text=False)
            return "".join(s.text.strip() for s in segments)


def decode_mp3(data):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise Unavailable("ffmpeg is required for MP3 input")
    try:
        result = subprocess.run(
            [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
             "-protocol_whitelist", "pipe", "-f", "mp3", "-i", "pipe:0",
             "-t", "45.1", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
            input=data, capture_output=True, timeout=12, check=False)
    except subprocess.TimeoutExpired as exc:
        raise InvalidAudio("MP3 decoding timed out") from exc
    if result.returncode or not result.stdout or len(result.stdout) > 45 * 32000:
        raise InvalidAudio("expected a valid MP3 of at most 45 seconds")
    return result.stdout
