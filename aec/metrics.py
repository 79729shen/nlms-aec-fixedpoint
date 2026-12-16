"""Objective metrics for echo cancellation."""

from __future__ import annotations

import numpy as np

_EPS = 1e-300


def power_ratio_db(num, den) -> float:
    """10*log10( sum(num^2) / sum(den^2) )."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    return float(10 * np.log10((np.sum(num**2) + _EPS) / (np.sum(den**2) + _EPS)))


def erle_db(d, e) -> float:
    """Echo return loss enhancement: microphone power over output power.

    Meaningful only where the microphone holds echo (and noise) but no
    near-end speech.
    """
    return power_ratio_db(d, e)


def echo_reduction_db(echo, echo_est) -> float:
    """Echo power over residual-echo power, using the known echo component.

    Usable during double-talk too, because it does not depend on the
    near-end speech. Only available in simulation.
    """
    echo = np.asarray(echo, dtype=np.float64)
    return power_ratio_db(echo, echo - np.asarray(echo_est, dtype=np.float64))


def misalignment_db(h_true, w) -> float:
    """20*log10( ||h - w|| / ||h|| ); h and w are zero-padded to equal length."""
    h = np.asarray(h_true, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = max(len(h), len(w))
    hp = np.zeros(n)
    wp = np.zeros(n)
    hp[: len(h)] = h
    wp[: len(w)] = w
    return float(20 * np.log10(np.linalg.norm(hp - wp) / np.linalg.norm(hp) + _EPS))


def sqnr_db(reference, test) -> float:
    """Reference power over the power of (reference - test)."""
    reference = np.asarray(reference, dtype=np.float64)
    return power_ratio_db(reference, reference - np.asarray(test, dtype=np.float64))


def windowed_ratio_db(num, den, win: int, hop: int, min_num_power: float = 0.0):
    """Short-time power ratio in dB.

    Windows whose numerator power is below `min_num_power` (mean square) are
    returned as NaN, so pauses in speech do not produce meaningless values.
    """
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    starts = np.arange(0, len(num) - win + 1, hop)
    centres = starts + win // 2
    out = np.full(len(starts), np.nan)
    for i, s in enumerate(starts):
        pn = np.mean(num[s : s + win] ** 2)
        if pn > min_num_power:
            out[i] = 10 * np.log10((pn + _EPS) / (np.mean(den[s : s + win] ** 2) + _EPS))
    return centres, out
