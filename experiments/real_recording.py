"""Run the echo cancellers on a real loudspeaker -> microphone recording.

    python -m experiments.real_recording            # reads data/real/, writes results/real/

The recording comes from tools/record_echo.py: a noise burst, then far-end
speech, played through a PC loudspeaker while the microphone records.

Steps
-----
1. Resample both signals to 16 kHz.
2. Align: the playback/recording latency of the PC (tens of ms) is measured
   on the noise burst and removed, keeping 3 ms before the first arrival.
3. Estimate the room impulse response from the noise burst (least squares),
   to see how long the echo really lasts.
4. Single-talk (real): run the cancellers on the speech part.
5. Double-talk (semi-real): add near-end speech digitally, 13 dB above the
   recorded echo, starting 6 s into the speech part and lasting one sentence
   (the scenario A near-end clip, about 8 s), as in scenario A.
   The recorded echo is real; only the near-end talker is added in software,
   so the near-end reference is known exactly and PESQ can be computed.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, resample_poly

from aec import metrics as M
from aec import nlms_float, to_q15
from aec import signals as S
from aec.fdkf import fdkf
from aec.res import apply_gains, res_gains

try:
    from pesq import pesq
    from pystoi import stoi
except ImportError:  # optional
    pesq = stoi = None

ROOT = Path(__file__).resolve().parent.parent
FS = S.FS
LEAD = 48                     # samples (3 ms) kept before the first arrival after alignment
DT_START = 6.0                # seconds into the speech part; double-talk lasts one near-end sentence
NEAR_TO_ECHO_DB = 13.0
STEADY = 2 * FS

C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def r2(v):
    return None if v is None else round(float(v), 2)


def load(path: Path):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        fs, x = wavfile.read(path)
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x[:, 0]
    return fs, x / 32768.0


def to16k(x, fs):
    r = Fraction(FS, fs)
    return resample_poly(x, r.numerator, r.denominator)


def first_arrival(played, mic, a, b, max_lag):
    """Lag (samples) of the first clear peak of the cross-correlation on the noise burst."""
    ref = played[a:b]
    seg = mic[a:b + max_lag]
    c = np.abs(correlate(seg, ref, mode="valid", method="fft"))
    return int(np.argmax(c > 0.3 * c.max())), int(np.argmax(c))


def estimate_ir(x, d, a, b, n_taps):
    """Least-squares impulse response from the noise burst (time-domain, regularised)."""
    from numpy.lib.stride_tricks import sliding_window_view
    xp = np.concatenate([np.zeros(n_taps - 1), x])
    X = sliding_window_view(xp, n_taps)[a:b][:, ::-1]
    R = X.T @ X + 1e-6 * np.trace(X.T @ X) / n_taps * np.eye(n_taps)
    return np.linalg.solve(R, X.T @ d[a:b])


def style(ax, xlabel=None, ylabel=None):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)


def run_methods(x, d, echo, L, dt):
    """The same canceller variants as in the simulations, with filter length L."""
    oracle = np.zeros(len(x), dtype=bool)
    oracle[dt] = True
    k = fdkf(x, d, L=L)
    G = res_gains(k["e"], x, k["P"], k["block"])
    return {
        "geigel": nlms_float(x, d, L, mu=0.5, dtd_threshold=0.5, hangover=960),
        "residual_echo": nlms_float(x, d, L, mu=0.5, step_control="residual_echo", delay_taps=32),
        "kalman": k,
        "kalman_res": {"e": apply_gains(k["e"], G, k["block"]),
                       "res_echo": apply_gains(echo - k["y"], G, k["block"])},
        "ideal_detector": nlms_float(x, d, L, mu=0.5, freeze_mask=oracle),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/real", help="folder with played.wav, mic.wav, info.json")
    ap.add_argument("--out", default="results/real", help="output folder")
    ap.add_argument("--taps", type=int, default=2048, help="filter length for the main comparison")
    args = ap.parse_args()
    data, out = ROOT / args.data, ROOT / args.out
    (out / "audio").mkdir(parents=True, exist_ok=True)

    info = json.loads((data / "info.json").read_text(encoding="utf-8"))
    fs_p, played = load(data / "played.wav")
    fs_m, mic = load(data / "mic.wav")
    if fs_p != fs_m:
        raise ValueError("played.wav and mic.wav have different sample rates")
    played, mic = to16k(played, fs_p), to16k(mic, fs_m)
    n = min(len(played), len(mic))
    played, mic = played[:n], mic[:n]
    scale = FS / fs_p
    na, nb = (int(v * scale) for v in info["marks_samples"]["noise"])
    sa, sb = (int(v * scale) for v in info["marks_samples"]["speech"])

    first, peak = first_arrival(played, mic, na, nb, int(0.5 * FS))
    shift = max(0, first - LEAD)
    x_al = np.concatenate([np.zeros(shift), played])[:n]          # far-end delayed to line up

    # room impulse response from the noise burst
    ir = estimate_ir(x_al, mic, na + 2000, nb, 4096)
    env = 10 * np.log10(np.cumsum((ir**2)[::-1])[::-1] / np.sum(ir**2) + 1e-12)   # energy decay curve
    t_m20 = float(np.argmax(env < -20) / FS)
    t_m30 = float(np.argmax(env < -30) / FS) if (env < -30).any() else None
    cover = {Lt: r2(-10 * np.log10(max(1e-12, np.sum(ir[Lt:] ** 2) / np.sum(ir**2))))
             for Lt in (512, 1024, 2048)}

    # speech part: real single talk; semi-real double talk
    seg = slice(sa, min(n, sb + int(1.0 * FS)))
    x = x_al[seg]
    echo = mic[seg]                                                # recorded echo + room noise
    N = len(x)
    a = int(DT_START * FS)
    near_clip = S.load_clip(S.NEAR_END_CLIP)          # one whole sentence: natural start and end
    b = min(a + len(near_clip), N - STEADY)
    near_clip = near_clip[: b - a]
    near = np.zeros(N)
    gain = np.sqrt(np.mean(echo[a:b] ** 2) / np.mean(near_clip**2)) * 10 ** (NEAR_TO_ECHO_DB / 20)
    ramp = int(0.01 * FS)
    fade = np.ones(b - a)
    fade[:ramp] = np.linspace(0, 1, ramp)
    fade[-ramp:] = np.linspace(1, 0, ramp)
    near[a:b] = near_clip * gain * fade
    d = echo + near
    k = min(1.0, 0.99 / np.abs(d).max())                          # keep the mix within full scale
    xq, dq = to_q15(x) / 32768.0, to_q15(k * d) / 32768.0
    echo_q, near_q = k * echo, k * near

    st, dt, end = slice(a - STEADY, a), slice(a, b), slice(N - STEADY, N)
    results = {"recording": {k: info[k] for k in ("mic_device", "speaker_device", "fs") if k in info},
               "latency_ms_removed": r2(1000 * shift / FS),
               "first_arrival_ms": r2(1000 * first / FS), "strongest_arrival_ms": r2(1000 * peak / FS),
               "echo_dbfs": r2(10 * np.log10(np.mean(echo_q[st] ** 2))),
               "room_noise_dbfs": r2(10 * np.log10(np.mean(mic[int(0.1 * FS):int(0.9 * FS)] ** 2))),
               "ir_decay_20db_ms": r2(1000 * t_m20),
               "ir_decay_30db_ms": r2(1000 * t_m30) if t_m30 is not None else None,
               "ir_energy_beyond_taps_db": cover, "runs": {}}

    for Lt in sorted({512, args.taps}):
        runs = run_methods(xq, dq, echo_q, Lt, dt)
        for name, r in runs.items():
            e = r["e"]
            left = r["res_echo"] if "res_echo" in r else echo_q - r["y"]
            m = {"single_talk_erle_db": r2(M.erle_db(dq[st], e[st])),
                 "double_talk_echo_reduction_db": r2(M.power_ratio_db(echo_q[dt], left[dt])),
                 "after_double_talk_erle_db": r2(M.erle_db(dq[end], e[end]))}
            if pesq is not None:
                m["double_talk_pesq_wb"] = r2(pesq(FS, near_q[dt], e[dt], "wb"))
                m["double_talk_stoi"] = round(float(stoi(near_q[dt], e[dt], FS)), 3)
            results["runs"].setdefault(f"L{Lt}", {})[name] = m
            if Lt == args.taps and name in ("geigel", "kalman_res"):
                wavfile.write(out / "audio" / f"real_out_{name}_L{Lt}.wav", FS, to_q15(e))
    if pesq is not None:
        results["unprocessed_double_talk_pesq_wb"] = r2(pesq(FS, near_q[dt], dq[dt], "wb"))
    wavfile.write(out / "audio" / "real_microphone_with_near_end.wav", FS, to_q15(dq))
    wavfile.write(out / "audio" / "real_microphone_echo_only.wav", FS, to_q15(echo_q))

    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=200)
    t = np.arange(len(env)) / FS * 1000
    ax.plot(t, env, color=C_BLUE, linewidth=2)
    for Lt, col in ((512, C_ORANGE), (args.taps, C_AQUA)):
        ax.axvline(1000 * Lt / FS, color=col, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.text(1000 * Lt / FS + 3, -5, f"{Lt} taps", color=INK2, fontsize=8.5)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(-50, 2)
    style(ax, "Time (ms, latency removed, 3 ms lead kept)", "Energy left in the tail (dB)")
    ax.set_title("Measured loudspeaker-to-microphone response (energy decay)", color=INK,
                 fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig5_real_impulse_response.png")
    plt.close(fig)

    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
