"""The film's sound, made from nothing but sums and noise, and timed by the film's own arm, arc and sparks.

    py -3.12 sound.py silent.mp4 bronze.mp4
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
import wave

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, sosfilt

import film as fm

RATE = 48000


def band(x, lo, hi, order=2):
    if lo is None:
        sos = butter(order, hi, "low", fs=RATE, output="sos")
    elif hi is None:
        sos = butter(order, lo, "high", fs=RATE, output="sos")
    else:
        sos = butter(order, (lo, hi), "band", fs=RATE, output="sos")
    return sosfilt(sos, x)


def smooth(x, seconds):
    k = max(1, int(seconds * RATE))
    c = np.cumsum(np.concatenate([np.zeros(k), x, np.full(k, x[-1])]))
    return ((c[k:] - c[:-k]) / k)[k // 2:k // 2 + len(x)]


def scatter(n, at, make):
    """A short sound at each of the times `at`, made anew every time: one sound over and over rings at its own pitch."""
    out = np.zeros(n + RATE)
    for x in at[at < n / RATE]:
        one = make()
        k = int(x * RATE)
        out[k:k + len(one)] += one
    return out[:n]


def limit(x, top, reach=0.004):
    """Turn the loudest moments down, starting just before them. Cutting them off would add a rasp."""
    k = 2 * int(reach * RATE) + 1
    need = maximum_filter1d(np.maximum(np.abs(x).max(1) / top, 1.0), k)
    return x / uniform_filter1d(need, k)[:, None]


def build():
    n = int(fm.LENGTH * RATE)
    t = np.arange(n) / RATE
    rng = np.random.default_rng(5)
    white = rng.standard_normal(n)
    A, B, C = (fm.SHOTS[k][0] for k in "ABC")

    slow = np.arange(0, fm.LENGTH, 1 / 200)
    def lit(x):
        return 1.0 if x < B else float(fm.LAPSE.blade(x - B)[2]) if x < C else 0.0
    on = smooth(np.interp(t, slow, [lit(x) for x in slow]), 0.025)
    close = np.where(t < B, 1.0, 0.42)

    # The hall: a low fan and air.
    air = band(white, None, 260) * 0.9 + band(rng.standard_normal(n), 300, 1800, 1) * 0.10
    hum = sum(a * np.sin(2 * math.pi * f * t + p) for f, a, p in ((49.6, .5, 0), (99.4, .35, 1), (148.7, .12, 2)))
    hall = 0.055 * air + 0.010 * hum

    # The arc: metal goes over in drops, some 110 a second, each a small crack.
    drops = np.cumsum(rng.gamma(5.0, 1 / 110 / 5.0, int(fm.LENGTH * 130)))
    m = np.arange(int(0.006 * RATE)) / RATE
    buzz = scatter(n, drops, lambda: rng.lognormal(0, 0.45) * np.exp(-m / 0.0011) * rng.standard_normal(len(m)))
    buzz = band(buzz, 350, 7500) + 0.25 * band(rng.standard_normal(n), 2500, 9000) * (0.6 + 0.4 * np.sin(2 * math.pi * 100 * t))
    arc = 0.115 * buzz * on * close

    # Spatter: a tick for each bead that flies, high or low by its size.
    mb = np.arange(int(0.012 * RATE)) / RATE
    def bead():
        pitch = 2600 * 2 ** rng.uniform(0, 1.7)
        return rng.lognormal(-0.3, 0.7) * np.exp(-mb / rng.uniform(0.0007, 0.0022)) * np.sin(2 * math.pi * pitch * mb)
    spit = 0.030 * scatter(n, fm_sparks(), bead) * close

    # The motors sing with their speed.
    arm = fm.ArmPath()
    v = np.abs(np.diff(arm.q, axis=0, append=arm.q[-1:])) * arm.RATE
    for c in (B, C):
        k = int(c * arm.RATE)
        v[k - 3:k + 3] = v[k + 4]
    T = np.arange(len(v)) / arm.RATE
    whine = np.zeros(n)
    for j, (base, gain) in enumerate(((210, 1.0), (170, 1.2), (190, 1.0), (420, .35), (380, .35), (520, .25))):
        w = smooth(np.interp(t, T, v[:, j]), 0.05)
        f = base * (0.35 + 1.1 * np.minimum(w, 4.0) ** 0.7)
        ph = 2 * math.pi * np.cumsum(f) / RATE
        whine += gain * np.minimum(w, 2.0) ** 0.8 * (np.sin(ph) + 0.4 * np.sin(2.01 * ph) + 0.2 * np.sin(5.03 * ph))
    motors = band(whine, 120, 3500) * np.where(t < B, 0.012, np.where(t < C, 0.007, 0.015))

    # The table going round, and the arc's last tick as it dies.
    turn = np.interp(t, slow, np.gradient([fm.LAPSE.turn(x - B) if B <= x < C else 0.0 for x in slow], slow) * ((slow >= B + .02) & (slow < C - .02)))
    table = 0.020 * band(rng.standard_normal(n), 60, 420) * smooth(turn, 0.04)

    # Quiet metal cooling at the end.
    cool = np.zeros(n)
    for _ in range(15):
        at0, f0 = rng.uniform(C + 0.3, fm.LENGTH - 0.6) ** 1.0, rng.uniform(1700, 3900)
        m = np.arange(int(0.35 * RATE)) / RATE
        k = int(at0 * RATE)
        cool[k:k + len(m)] += rng.uniform(.2, 1) * np.exp(-m / 0.045) * np.sin(2 * math.pi * f0 * m)
    dry = arc + spit + motors + table + 0.012 * cool

    # A large room: a decaying tail for each ear.
    m = np.arange(int(1.9 * RATE)) / RATE
    out = []
    for ear in range(2):
        tail = band(np.random.default_rng(40 + ear).standard_normal(len(m)) * np.exp(-m / 0.42), 150, 4200)
        tail /= np.sqrt((tail ** 2).sum())
        wet = fftconvolve(dry * np.where(t < B, 0.30, 0.65), tail)[:n]
        shift = np.roll(hall, 700 * ear)
        out.append(shift + dry * np.where(t < B, 0.95, 0.6) + wet)
    x = np.stack(out, 1)
    fade = np.minimum(np.clip(t / 0.35, 0, 1), np.clip((fm.LENGTH - t) / 1.1, 0, 1)) ** 1.5
    # Kept well below full scale, or the encoder overshoots it.
    return limit(x * fade[:, None] * 0.67 / np.percentile(np.abs(x), 99.7), 0.6)


def fm_sparks():
    """When beads fly: the same draw as the film's."""
    class Nothing:
        def add(self, _):
            pass
    return fm.Sparks(Nothing()).born


def main():
    silent, out = sys.argv[1:3]
    probe = subprocess.run([fm.FFMPEG, "-hide_banner", "-i", silent], capture_output=True, text=True).stderr
    h, m, s = map(float, re.search(r"Duration: (\d+):(\d+):([\d.]+)", probe).groups())
    if abs(3600 * h + 60 * m + s - fm.LENGTH) > 1.5 / fm.FPS:
        raise SystemExit(f"{silent} is {3600 * h + 60 * m + s:.2f} s long, the film {fm.LENGTH} s")
    x = build()
    wav = out.rsplit(".", 1)[0] + ".wav"
    with wave.open(wav, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((x * 32000).astype("<i2").tobytes())
    print(f"peak {np.abs(x).max():.2f}, rms by shot", [round(float(np.sqrt((x[int(a * RATE):int(b * RATE)] ** 2).mean())), 3) for a, b in fm.SHOTS.values()])
    subprocess.run([fm.FFMPEG, "-y", "-loglevel", "error", "-i", silent, "-i", wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-aac_pns", "0", "-aac_tns", "0", "-shortest", "-movflags", "+faststart", out], check=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
