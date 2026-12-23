"""One detector per microphone connection. Audio is mono 16 kHz PCM16LE."""
from collections import deque
from math import sqrt

import numpy as np

FRAME_MS = 20
FRAME_BYTES = 640
MAX_FRAMES = 45_000 // FRAME_MS
PENDING_FRAMES = 400 // FRAME_MS
MIN_ONSET_RMS = 32.0  # about -60 dBFS on the unmodified int16 input


class Endpoint:
    """Causal acoustic heuristic. One call to feed() consumes exactly 20 ms.

    pending is a reversible hint, never permission to play a reply. Only a
    nonempty result from feed() or take() commits a turn. No gain is applied
    to the audio sent to recognition.
    """

    def __init__(self, slow=False):
        self.slow = slow
        self._hold = 0
        self.preroll = deque(maxlen=10)
        self.audio = bytearray()
        self.noise = 10.0
        self._level = 0.0
        self._resuming = False
        self.onset = 0
        self.pause = 0
        self.longest_pause = 0

    @property
    def wait_frames(self):
        return max(self._base_wait, self._hold)

    @property
    def _base_wait(self):
        # Give a speaker who resumed after a long pause extra time on this turn.
        minimum = (1800 if self.slow else 1300) // FRAME_MS
        return min(2400 // FRAME_MS, max(minimum, self.longest_pause + 600 // FRAME_MS))

    @property
    def pending(self):
        return bool(self.audio) and self.pause >= self._base_wait - PENDING_FRAMES

    def defer(self):
        """Only the current gap may be extended by a local partial transcript."""
        if self.pending:
            self._hold = min(self._base_wait + 600 // FRAME_MS, 2400 // FRAME_MS)

    def protect_gap(self):
        """One conservative GRU vote. Never shorten a wait or stack with ASR."""
        if self.audio and self.pause:
            self._hold = max(self._hold, min(self._base_wait + 300 // FRAME_MS, 2400 // FRAME_MS))

    def take(self):
        self._hold = 0
        audio = bytes(self.audio)
        self.audio.clear()
        self.preroll.clear()
        self.pause = self.longest_pause = self.onset = 0
        self._level = 0.0
        self._resuming = False
        return audio

    def _voiced(self, frame):
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32)
        energy = float(samples @ samples)
        rms = sqrt(energy / samples.size)
        # Adjacent samples in broadband hiss are largely uncorrelated. Require
        # a smoother onset, then relax the gate for softer syllables.
        active = bool(self.audio)
        if active:
            gate = max(MIN_ONSET_RMS * .65, self.noise * 1.9, self._level * .14)
        else:
            gate = max(MIN_ONSET_RMS, self.noise * 2.8)
        if rms >= gate:
            similarity = float(samples[:-1] @ samples[1:]) / energy
            if similarity >= (.25 if active else .50):
                # Track syllable peaks with a slower release. Ignore the first
                # tentative frame after a pause, which could just be a click.
                if self.pause < 5 or self._resuming:
                    rate = .24 if rms > self._level else .012
                    self._level += rate * (rms - self._level)
                return True

        self._level *= .998
        # Learn only from likely background. Limit upward steps so a click
        # cannot make a following soft utterance inaudible.
        if not active or self.pause >= 10:
            observation = min(rms, max(2 * self.noise, MIN_ONSET_RMS))
            self.noise += .06 * (observation - self.noise)
        return False

    def feed(self, frame):
        if len(frame) != FRAME_BYTES:
            raise ValueError("expected one 20 ms PCM frame")
        voiced = self._voiced(frame)
        if not self.audio:
            self.preroll.append(frame)
            self.onset = self.onset + 1 if voiced else 0
            if self.onset < 3:
                if not voiced:
                    self._level = 0.0
                return None
            self.audio.extend(b"".join(self.preroll))
            self.preroll.clear()
        else:
            self.audio.extend(frame)
        if voiced and self.pause >= 5 and not self._resuming:
            # Keep a single click from cancelling a pending end of turn.
            self._resuming = True
        elif voiced:
            self._hold = 0
            self.longest_pause = max(self.longest_pause, self.pause)
            self.pause = 0
            self._resuming = False
        else:
            self.pause += 1 + int(self._resuming)
            self._resuming = False
        if self.pause >= self.wait_frames:
            return self.take()
        if len(self.audio) >= MAX_FRAMES * FRAME_BYTES:
            self.take()
            raise ValueError("turn exceeds 45 seconds")
        return None
