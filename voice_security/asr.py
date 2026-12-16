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


ROOT = Path(__file__).resolve().parents[1]


def ffmpeg_path():
    bundled = ROOT / "bin" / "ffmpeg.exe"
    return str(bundled) if bundled.is_file() else shutil.which("ffmpeg")


class LocalASR:
    """Explicitly local. The recognizer is shared, streams are per utterance."""

    def __init__(self, directory=None, backend=None):
        self.directory = Path(directory or os.getenv("ASR_MODEL_DIR") or ROOT / "models" / "paraformer")
        self.backend = backend or os.getenv("ASR_BACKEND") or (
            "whisper" if (self.directory / "model.bin").is_file() else "paraformer")
        self.model = None
        self.lock = Lock()

    def load(self):
        with self.lock:
            if self.model is not None:
                return
            try:
                if self.backend == "paraformer":
                    weights = self.directory / "model.int8.onnx"
                    tokens = self.directory / "tokens.txt"
                    if not tokens.is_file() or not weights.is_file() or not weights.stat().st_size:
                        raise Unavailable("local Paraformer model missing")
                    import sherpa_onnx
                    self.model = sherpa_onnx.OfflineRecognizer.from_paraformer(
                        paraformer=str(weights), tokens=str(tokens), num_threads=4, provider="cpu")
                elif self.backend == "whisper":
                    if not (self.directory / "model.bin").is_file():
                        raise Unavailable("local Whisper model missing")
                    from faster_whisper import WhisperModel
                    self.model = WhisperModel(str(self.directory), device="cpu", compute_type="int8",
                                              local_files_only=True, cpu_threads=4)
                else:
                    raise Unavailable("unknown ASR backend")
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                raise Unavailable("local ASR model could not be loaded") from exc

    def transcribe(self, pcm):
        if not pcm or len(pcm) % 2 or len(pcm) > 45 * 32000:
            raise InvalidAudio("expected mono PCM16 of at most 45 seconds")
        self.load()
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        if not np.any(samples):
            return ""
        with self.lock:
            try:
                if self.backend == "paraformer":
                    stream = self.model.create_stream()
                    stream.accept_waveform(16000, samples)
                    self.model.decode_stream(stream)
                    return stream.result.text.strip()
                segments, _ = self.model.transcribe(samples, language="zh", beam_size=3,
                                                    condition_on_previous_text=False)
                return "".join(s.text.strip() for s in segments)
            except (ValueError, OSError, RuntimeError) as exc:
                raise Unavailable("local ASR inference failed") from exc


def decode_mp3(data):
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise Unavailable("ffmpeg is required for MP3 input")
    try:
        result = subprocess.run(
            [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
             "-protocol_whitelist", "pipe", "-f", "mp3", "-i", "pipe:0",
             "-t", "45.1", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
            input=data, capture_output=True, timeout=12, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as exc:
        raise InvalidAudio("MP3 decoding timed out") from exc
    except OSError as exc:
        raise Unavailable("ffmpeg could not be started") from exc
    if result.returncode or not result.stdout or len(result.stdout) > 45 * 32000:
        raise InvalidAudio("expected a valid MP3 of at most 45 seconds")
    return result.stdout
