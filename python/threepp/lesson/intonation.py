"""Does a spoken statement end like a question? `rising` finds the sentences of a clip whose last
word stays up, for the cloned-voice worker, which then reads the line again. Numpy only: the worker
runs it in the voice's own environment."""
from __future__ import annotations

import re

import numpy as np

__all__ = ["RATE", "pitch", "usual_pitch", "rising"]

RATE = 16000                # every clip here is mono at this rate
HOP, WINDOW, _FFT = 80, 720, 2048       # 5 ms steps, 45 ms windows
VOICED, LOUD = 0.65, 0.1    # a frame with a pitch: how periodic it is at least, and how loud against the clip's loudest
LIMIT = 3.0                 # semitones over the speaker's usual pitch: statements end below it, questions well above
CLEAR = 0.82                # how periodic an ending must be to count: a creaky one is not, and reads an octave high


def pitch(x, low=60.0, high=500.0):
    """(semitones over 100 Hz, loudness 0..1, how periodic 0..1) every 5 ms of `x`: the normalised
    autocorrelation of each window, and the best smooth path through its peaks."""
    x = np.asarray(x, np.float64)
    x = np.fft.irfft(np.fft.rfft(x) * np.exp(-(np.fft.rfftfreq(len(x), 1 / RATE) / 1500) ** 8), len(x))
    lags = np.arange(int(RATE / high), int(RATE / low) + 1)
    window = np.hanning(WINDOW)
    own = np.fft.irfft(np.abs(np.fft.rfft(window, _FFT)) ** 2)[lags] / np.sum(window ** 2)
    y = np.pad(x, WINDOW // 2)
    n = (len(y) - WINDOW) // HOP
    frames = y[np.arange(n)[:, None] * HOP + np.arange(WINDOW)]
    frames = (frames - frames.mean(1, keepdims=True)) * window
    ac = np.fft.irfft(np.abs(np.fft.rfft(frames, _FFT)) ** 2)
    power = np.maximum(ac[:, 0], 1e-12)
    periodic = ac[:, lags] / power[:, None] / own
    tone = 12 * np.log2(RATE / lags / 100)
    gain = periodic + 0.02 * tone / 12                      # of two periods that fit, the shorter: half the pitch fits too
    jump = 0.1 * np.abs(tone[:, None] - tone[None])
    total, back = gain[0], np.zeros(periodic.shape, int)
    for k in range(1, n):
        came = total[None] - jump
        back[k] = came.argmax(1)
        total = gain[k] + came.max(1)
    path, i = np.zeros(n, int), int(total.argmax())
    for k in range(n - 1, -1, -1):
        path[k], i = i, back[k][i]
    return tone[path], np.sqrt(power / power.max()), periodic[np.arange(n), path]


def usual_pitch(x):
    """The middle of the speaker's pitch in a recording, in semitones over 100 Hz."""
    tone, loud, periodic = pitch(x)
    voiced = (periodic > VOICED) & (loud > LOUD)
    return float(np.median(tone[voiced])) if voiced.any() else float("nan")


def rising(x, say, words, usual):
    """[(sentence, semitones over `usual`)]: the statements in `say` that end high, like a question.
    `words` [(word, start, end)] are the times of its words in `x`, in seconds. What ends in a
    question mark, or trails off in dots, is left alone."""
    tokens = [w for w in say.split() if any(ch.isalnum() for ch in w)]
    if len(tokens) != len(words) or not np.isfinite(usual):
        return []
    f = 100 * 2 ** (usual / 12)
    tone, loud, periodic = pitch(x, max(50.0, f / 2), f * 2.6)
    out, first = [], 0
    for i, w in enumerate(tokens):
        end = re.search(r"(\.\.+|…|[.!?])[\"'”’)]*$", w)
        if not end and i + 1 < len(tokens):
            continue
        sentence = " ".join(tokens[first:i + 1])
        a = int(words[first][1] * RATE / HOP)
        b = int(words[i + 1][1] * RATE / HOP) if i + 1 < len(tokens) else len(tone)
        first = i + 1
        if end and end.group(1) not in (".", "!"):
            continue
        voiced = a + np.flatnonzero((periodic[a:b] > VOICED) & (loud[a:b] > LOUD))[-12:]      # its last 60 ms with a pitch
        if len(voiced) == 12 and periodic[voiced].mean() > CLEAR:
            high = float(np.median(tone[voiced])) - usual
            if high > LIMIT:
                out.append((sentence, round(high, 1)))
    return out
