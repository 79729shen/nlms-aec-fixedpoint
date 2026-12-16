"""Residual echo suppression (RES) after the frequency-domain Kalman filter.

The linear filter never removes all of the echo. A spectral gain per
frequency bin attenuates what is left:

    Psi_U(m, k) = sum_p P_p(m, k) |X(m - p, k)|^2      residual echo power
    Psi_E(m, k) = smoothed |E(m, k)|^2                  output power
    G(m, k)     = max(g_min, 1 - gamma * Psi_U / Psi_E)

P_p is the Kalman filter's own uncertainty, so the suppressor works hard
where the filter is unsure (start-up, double-talk) and leaves the signal
alone where the filter has converged. Near-end speech raises Psi_E, which
keeps the gain close to 1 in those bins.

Analysis/synthesis: square-root Hann window of 2B samples, hop B, so that
G = 1 reconstructs the input exactly (except at the very ends).
"""

from __future__ import annotations

import numpy as np


def _window(K: int) -> np.ndarray:
    n = np.arange(K)
    return np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * n / K))


def stft(sig, B: int) -> np.ndarray:
    """Frames m = 0..ceil(N/B): frame m covers samples [mB - B, mB + B)."""
    sig = np.asarray(sig, dtype=np.float64)
    K = 2 * B
    nf = -(-len(sig) // B) + 1
    pad = np.concatenate([np.zeros(B), sig, np.zeros(nf * B + B - len(sig))])
    frames = np.lib.stride_tricks.sliding_window_view(pad, K)[::B][:nf]
    return np.fft.rfft(frames * _window(K), axis=1)


def istft(S, B: int, n: int) -> np.ndarray:
    K = 2 * B
    nf = S.shape[0]
    frames = np.fft.irfft(S, K, axis=1) * _window(K)
    out = np.zeros(nf * B + B)
    for m in range(nf):
        out[m * B:m * B + K] += frames[m]
    return out[B:B + n]


def res_gains(e, x, P_hist, block: int, gamma: float = 1.0, g_min: float = 0.1,
              smooth: float = 0.5) -> np.ndarray:
    """Suppression gains G(m, k) for the output e of the Kalman filter."""
    B = int(block)
    E = stft(e, B)
    X2 = np.abs(stft(x, B)) ** 2
    nf, nbin = E.shape
    nb, Pn, _ = P_hist.shape
    G = np.ones((nf, nbin))
    psi_e = np.zeros(nbin)
    for m in range(nf):
        Pm = P_hist[min(m, nb - 1)]
        psi_u = np.zeros(nbin)
        for p in range(Pn):
            if m - p >= 0:
                psi_u += Pm[p] * X2[m - p]
        psi_e = smooth * psi_e + (1 - smooth) * np.abs(E[m]) ** 2
        G[m] = np.maximum(g_min, 1 - gamma * psi_u / (psi_e + 1e-20))
    return G


def apply_gains(sig, G, block: int) -> np.ndarray:
    """Apply suppression gains to any signal (used to split the output into
    its echo, near-end and noise parts, which the gains act on linearly)."""
    return istft(stft(sig, block) * G, block, len(sig))
