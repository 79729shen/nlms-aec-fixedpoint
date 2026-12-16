"""Why the simulation-tuned Kalman filter fails on real recordings.

    python -m experiments.why_real_device

On the first 6 dev far-end single-talk recordings (experiments/real_device_clips.json),
with the far end aligned offline (GCC-PHAT over the first 8 s, 64 samples of
margin), prints for each clip:
    device gain       microphone level minus loudspeaker level (dB)
    delay             loudspeaker -> microphone (ms)
    LS bound          echo reduction of the best fixed 1024-tap filter, fitted
                      by least squares on the scored half itself (an upper
                      bound for any fixed linear filter)
    NLMS              time-domain NLMS, 512 taps, mu = 0.5
    FDKF (simulation) the frequency-domain Kalman filter of section 5 with its
                      simulation settings (A = 0.9998, p0 = 0.1)
    P after 2 s       its mean uncertainty after 2 s (it starts at 0.1)
All echo reductions are ERLE on the scored half (microphone / output power).

Then, for all 50 dev recordings, the confidence (peak / mean of the GCC-PHAT
correlation) that the online delay estimator of aec/realtime.py sees: this is
how its lock threshold of 18 was set.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aec import nlms_float  # noqa: E402
from aec import realtime as RT  # noqa: E402
from aec.fdkf import fdkf  # noqa: E402
from experiments import real_device as RD  # noqa: E402

FS = 16000


def offline_delay(x, d, seconds=8, max_ms=1000):
    n = min(len(x), len(d), seconds * FS)
    R = np.fft.rfft(d[:n], 2 * n) * np.conj(np.fft.rfft(x[:n], 2 * n))
    r = np.fft.irfft(R / (np.abs(R) + 1e-12))[: int(max_ms * FS / 1000)]
    return int(np.argmax(r))


def ls_bound(x, d, part, L=1024, reg=1e-6):
    rows = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.zeros(L - 1), x]), L)[:, ::-1]
    idx = np.arange(part.start, part.stop, 2)
    X = rows[idx]
    R = X.T @ X
    w = np.linalg.solve(R + reg * np.trace(R) / L * np.eye(L), X.T @ d[idx])
    e = d[part] - rows[part] @ w
    return 10 * np.log10(np.sum(d[part] ** 2) / np.sum(e ** 2))


def erle(d, e, part):
    return 10 * np.log10(np.sum(d[part] ** 2) / np.sum(e[part] ** 2))


def main():
    names = [c["name"] for c in RD.clips() if c["split"] == "dev" and c["scenario"] == "farend-singletalk"][:6]
    print(f"{'clip':>16s} {'gain':>6s} {'delay':>7s} {'LS bound':>9s} {'NLMS':>6s} {'FDKF(sim)':>10s} {'P after 2 s':>12s}")
    for name in names:
        x, d = RD.load(name)
        n = len(d)
        part = slice(n // 2, n)
        dl = offline_delay(x, d)
        s = max(0, dl - 64)
        xa = np.concatenate([np.zeros(s), x[: n - s]])
        gain = 10 * np.log10(np.mean(d ** 2) / np.mean(x ** 2))
        r = fdkf(xa, d, L=512, block=128, A=0.9998, p0=0.1)
        p2 = float(r["P"][int(2 * FS / 128)].mean())
        e_n = nlms_float(xa, d, L=512, mu=0.5)["e"]
        print(f"{name[-16:]:>16s} {gain:5.1f}  {dl / 16:5.0f}ms {ls_bound(xa, d, part):8.1f}  {erle(d, e_n, part):5.1f} "
              f"{erle(d, r['e'], part):9.1f}  {p2:11.1e}")

    print("\ndelay-estimator confidence on the dev recordings (median / max over its updates)")
    conf = {}
    for c in RD.clips():
        if c["split"] != "dev":
            continue
        x, d = RD.load(c["name"])
        de = RT.DelayEstimator(min_conf=float("inf"))          # record only, never lock
        seen = []
        for b in range(len(d) // 128):
            u = de.updates
            de.push(x[b * 128:(b + 1) * 128], d[b * 128:(b + 1) * 128])
            if de.updates > u:
                seen.append(de.last_conf)
        conf.setdefault(c["scenario"], []).append((np.median(seen), max(seen)) if seen else (0.0, 0.0))
    for sc, v in conf.items():
        med = np.array([m for m, _ in v])
        mx = np.array([m for _, m in v])
        print(f"  {sc:20s} clips {len(v):2d}  median of medians {np.median(med):5.1f}  "
              f"clips with median >= 18: {int(np.sum(med >= 18)):2d}  highest max {mx.max():5.1f}")


if __name__ == "__main__":
    main()
