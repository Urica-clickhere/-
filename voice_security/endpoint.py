"""One detector per microphone connection. Audio is mono 16 kHz PCM16LE."""
from collections import deque

import numpy as np

FRAME_MS = 20
FRAME_BYTES = 640
MAX_FRAMES = 45_000 // FRAME_MS


class Endpoint:
    def __init__(self):
        self.preroll = deque(maxlen=10)
        self.audio = bytearray()
        self.noise = 45.0
        self.onset = 0
        self.pause = 0
        self.longest_pause = 0

    @property
    def wait_frames(self):
        # Give a speaker who resumed after a long pause extra time on this turn.
        return min(120, max(65, self.longest_pause + 30))

    def take(self):
        audio = bytes(self.audio)
        self.audio.clear()
        self.preroll.clear()
        self.pause = self.longest_pause = self.onset = 0
        return audio

    def feed(self, frame):
        if len(frame) != FRAME_BYTES:
            raise ValueError("expected one 20 ms PCM frame")
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32)
        rms = float(np.sqrt(np.mean(samples * samples)))
        voiced = rms >= max(110, self.noise * 3)
        if not self.audio:
            self.preroll.append(frame)
            self.onset = self.onset + 1 if voiced else 0
            if not voiced:
                self.noise = .96 * self.noise + .04 * rms
            if self.onset < 3:
                return None
            self.audio.extend(b"".join(self.preroll))
            self.preroll.clear()
        else:
            self.audio.extend(frame)
        if voiced:
            self.longest_pause = max(self.longest_pause, self.pause)
            self.pause = 0
        else:
            self.pause += 1
        if self.pause >= self.wait_frames:
            return self.take()
        if len(self.audio) >= MAX_FRAMES * FRAME_BYTES:
            self.take()
            raise ValueError("turn exceeds 45 seconds")
        return None
