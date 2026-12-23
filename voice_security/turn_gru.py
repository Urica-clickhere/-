"""Frozen three-seed, single-channel turn predictor. No torch or pickle at runtime."""
from hashlib import sha256
from collections import deque
from io import BytesIO
import logging
from pathlib import Path
from threading import Lock

import numpy as np

WEIGHT_SHA256 = "e2b433ad1b4be3dd774026da73a28ffb4c257bab3a33acd64bd80ddcf8ed9811"
DEFAULT = Path(__file__).with_name("turn_gru.npz")
GAP = 15
FRAMES = 161
STEP = 320
WIN = np.hanning(STEP).astype(np.float32)
LOG = logging.getLogger(__name__)


def _bank():
    hz = np.fft.rfftfreq(512, 1 / 16000)
    e = 700 * (np.exp(np.linspace(np.log1p(60/700), np.log1p(7600/700), 26)) - 1)
    return np.array([np.maximum(0, np.minimum((hz-a)/(b-a), (c-hz)/(c-b)))
                     for a, b, c in zip(e, e[1:], e[2:])], np.float32).T.copy()


MEL = _bank()


def features(pcm):
    """3.22 s PCM16LE through the decision, excluding the last 20 ms guard frame."""
    if len(pcm) != FRAMES * STEP * 2:
        raise ValueError("Expected 161 frames")
    z = np.frombuffer(pcm, "<i2")[:-STEP].reshape(-1, STEP).astype(np.float32)
    z -= z.mean(1, keepdims=True)
    rms = np.sqrt((z*z).mean(1))
    power = np.abs(np.fft.rfft(z*WIN, 512, axis=1))**2
    mel = 10*np.log10(np.maximum(power @ MEL, 1))
    ac = np.fft.irfft(power, 512, axis=1)
    ac = ac[:, :191] / np.maximum(ac[:, :1], 1)
    zcr = ((z[:, 1:] > 0) != (z[:, :-1] > 0)).mean(1)
    pitch = ac[:, 36:190].max(1)
    lag = ac[:, 36:190].argmax(1) + 36
    stats = np.column_stack((20*np.log10(np.maximum(rms, 1)), ac[:, 1], zcr,
                             np.abs(z).max(1)/(rms+1), pitch, np.where(pitch > .22, 16000/lag, 0),
                             power[:, 4:124].sum(1)/(power.sum(1)+1)))
    # Reproduce the precision of the offline feature cache before normalization.
    f = np.column_stack((stats, mel)).astype(np.float32).astype(np.float16).astype(np.float32)
    db = f[:, :1] - np.percentile(f[:, :1], 90)
    bands = f[:, 7:] - f[:, 7:].mean(1, keepdims=True)
    x = np.column_stack((db, f[:, 1:7], bands, np.diff(db, axis=0, prepend=db[:1])))
    x = x.reshape(80, 2, -1)
    return np.column_stack((x.mean(1), x[:, :, 0].max(1), x[:, :, 4].max(1))).astype(np.float32)


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


class TurnGRU:
    def __init__(self, path=DEFAULT):
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != WEIGHT_SHA256:
            raise ValueError("Unverified GRU weights")
        with np.load(BytesIO(data), allow_pickle=False) as fp:
            if str(fp["schema"]) != "a22-turn-gru-v1":
                raise ValueError("Wrong GRU schema")
            self.threshold = float(fp["threshold"])
            self.w = {k: fp[k] for k in fp.files if k not in ("threshold", "schema")}

    def score(self, x):
        w = self.w
        inputs = np.clip((x - w["mu"][:, None]) / w["std"][:, None], -5, 5)
        gates = inputs @ w["wi"] + w["bi"][:, None]
        h = np.zeros((3, 72), np.float32)
        total = np.zeros_like(h)
        for i in range(80):
            # PyTorch gate order: reset, update, new. Reset follows recurrent projection.
            rec = (h[:, None] @ w["wh"])[:, 0] + w["bh"]
            g = gates[:, i]
            rz = _sigmoid(g[:, :144] + rec[:, :144])
            candidate = np.tanh(g[:, 144:] + rz[:, :72] * rec[:, 144:])
            h = candidate + rz[:, 72:] * (h - candidate)
            total += h
        y = np.concatenate([h, total/80], axis=1)
        y -= y.mean(1, keepdims=True)
        y /= np.sqrt((y*y).mean(1, keepdims=True) + 1e-5)
        logits = ((y*w["gamma"] + w["beta"]) * w["out"]).sum(1) + w["bias"]
        return float(_sigmoid(logits + w["correction"]).mean())


class TurnPolicy:
    """Share read-only weights, never audio or recurrent states, across sessions."""
    def __init__(self, enabled=True, path=DEFAULT):
        self.lock = Lock()
        self.calls = self.positive = 0
        self.model = None
        self.mode = "rules"
        if enabled:
            try:
                self.model = TurnGRU(path)
                self.mode = "gru"
            except Exception:
                self._fallback()

    def _fallback(self):
        with self.lock:
            self.mode = "fallback"
            self.model = None
        LOG.warning("GRU unavailable, using local endpoint rules")

    def stats(self):
        with self.lock:
            return dict(mode=self.mode, calls=self.calls, positive=self.positive)

    def predict(self, pcm):
        model = self.model
        if model is None:
            return False
        try:
            score = model.score(features(pcm))
            if not 0 <= score <= 1:
                raise ValueError("Invalid probability")
            positive = score >= model.threshold
        except Exception:
            self._fallback()
            return False
        with self.lock:
            self.calls += 1
            self.positive += int(positive)
        return positive


class TurnWindow:
    """One bounded stream per client. Keep leading quiet separate from ASR."""
    def __init__(self):
        self.history = deque(maxlen=FRAMES)
        self.last_pause = 0

    def clear(self):
        self.history.clear()
        self.last_pause = 0

    def push(self, frame, pause):
        previous = self.last_pause
        self.last_pause = pause
        self.history.append(frame)
        if previous < GAP and pause == GAP and len(self.history) == FRAMES:
            return b"".join(self.history)
        return None
