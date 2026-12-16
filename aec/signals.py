"""Test-signal construction: echo path, levels, and the double-talk scenario."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from scipy.io import wavfile

FS = 16000
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Scenario A (used to choose parameters, and the one on the demo page) and
# scenario B (hold-out check): different talkers and a different echo path.
# In A the near-end talker speaks one whole sentence, so double-talk starts
# and ends at natural speech boundaries.
FAR_END_CLIP = "3436-172162-0000.wav"   # A: far-end talker (male)
NEAR_END_CLIP = "LJ001-0005.wav"        # A: near-end talker (female), one full sentence
SCENARIO_B = {"far_clip": "198-209-0000.wav", "near_clip": "5703-47212-0000.wav", "seed": 2,
              "dt_start_s": 5.0, "dt_end_s": 10.0}


def synthetic_echo_path(L: int, fs: int = FS, delay_ms: float = 2.0, decay_ms: float = 4.0,
                        erl_db: float = 10.0, seed: int = 1) -> np.ndarray:
    """Synthetic echo path: bulk delay, then exponentially decaying random taps.

    The taps are scaled so that white noise through the path loses `erl_db`
    of power (echo return loss).
    """
    rng = np.random.default_rng(seed)
    delay = int(round(delay_ms * 1e-3 * fs))
    if delay >= L:
        raise ValueError("delay does not fit in L taps")
    k = np.arange(L - delay)
    tau = decay_ms * 1e-3 * fs
    h = np.zeros(L)
    h[delay:] = rng.standard_normal(L - delay) * np.exp(-k / tau)
    h *= 10 ** (-erl_db / 20) / np.linalg.norm(h)
    return h


def load_clip(name: str) -> np.ndarray:
    """Load a 16 kHz mono 16-bit WAV from data/ as float in [-1, 1)."""
    with warnings.catch_warnings():
        # some copies of the files carry an extra metadata chunk; the samples are unchanged
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        fs, x = wavfile.read(DATA_DIR / name)
    if fs != FS or x.ndim != 1 or x.dtype != np.int16:
        raise ValueError(f"{name}: expected 16 kHz mono int16")
    return x.astype(np.float64) / 32768.0


def set_rms_dbfs(x: np.ndarray, level_dbfs: float) -> np.ndarray:
    """Scale x so that its RMS equals `level_dbfs` (dB re full scale 1.0)."""
    rms = np.sqrt(np.mean(x**2))
    return x * (10 ** (level_dbfs / 20) / rms)


def white_noise(n: int, level_dbfs: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n) * 10 ** (level_dbfs / 20)


def double_talk_scenario(L: int = 512, erl_db: float = 10.0, speech_dbfs: float = -26.0,
                         echo_to_noise_db: float = 35.0, dt_start_s: float = 6.0,
                         dt_end_s: float | None = None, seed: int = 1,
                         far_clip: str = FAR_END_CLIP, near_clip: str = NEAR_END_CLIP) -> dict:
    """Far-end single talk -> double-talk -> far-end single talk.

    With `dt_end_s=None` the whole near-end clip is used, so double-talk ends
    where the near-end sentence ends; otherwise the clip is cut to fit.

    Returns a dict with (all float, 16 kHz):
        x     far-end signal
        echo  echo at the microphone (x filtered by h)
        near  near-end speech (zero outside the double-talk interval)
        noise microphone noise
        d     microphone signal = echo + near + noise
        h     echo path
        seg   sample ranges of the three phases
    """
    x = set_rms_dbfs(load_clip(far_clip), speech_dbfs)
    N = len(x)
    h = synthetic_echo_path(L, erl_db=erl_db, seed=seed)
    echo = np.convolve(x, h)[:N]

    near_sig = load_clip(near_clip)
    a = int(dt_start_s * FS)
    b = a + len(near_sig) if dt_end_s is None else int(dt_end_s * FS)
    if not 0 < a < b < N:
        raise ValueError("double-talk interval does not fit the far-end clip")
    if len(near_sig) < b - a:
        raise ValueError("near-end clip is shorter than the double-talk interval")
    near_sig = set_rms_dbfs(near_sig[: b - a], speech_dbfs)
    ramp = int(0.01 * FS)  # 10 ms fades avoid clicks at the edges
    fade = np.ones(b - a)
    fade[:ramp] = np.linspace(0, 1, ramp)
    fade[-ramp:] = np.linspace(1, 0, ramp)
    near = np.zeros(N)
    near[a:b] = near_sig * fade

    echo_rms_db = 10 * np.log10(np.mean(echo**2))
    noise = white_noise(N, echo_rms_db - echo_to_noise_db, seed + 100)
    d = echo + near + noise
    if max(np.abs(x).max(), np.abs(d).max()) >= 1.0:
        raise ValueError("scenario clips at full scale; lower speech_dbfs")

    return {
        "x": x, "echo": echo, "near": near, "noise": noise, "d": d, "h": h,
        "seg": {"single_1": (0, a), "double": (a, b), "single_2": (b, N)},
    }
