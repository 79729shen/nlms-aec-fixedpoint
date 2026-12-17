"""Run every experiment and regenerate results/ (numbers, figures, audio).

    python -m experiments.run_all                 # writes results/
    python -m experiments.run_all --out my_run    # writes my_run/ instead

Experiments
-----------
A  White-noise system identification: convergence rate against theory.
B  Speech double-talk scenario A, float models: NLMS with no detector /
   Geigel / residual-echo step control / ideal detector, the
   frequency-domain Kalman filter without and with residual echo suppression,
   and the full-covariance Kalman filter.
B2 The same seven on hold-out scenario B (other talkers, other echo path);
   no setting was tuned on B.
C  Step-size sweep with the Geigel detector.
D  Coefficient word-length sweep of the fixed-point model, with the peak word
   lengths seen in the accumulator and the update path.
E  Division methods in the fixed-point model: exact / reciprocal / shift.
"""

from __future__ import annotations

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.io import wavfile

from aec import metrics as M
from aec import nlms_fixed, nlms_float, to_q15
from aec import signals as S
from aec.fdkf import fdkf
from aec.kalman_full import kalman_full
from aec.res import apply_gains, res_gains

try:
    from pesq import pesq
    from pystoi import stoi
except ImportError:  # optional
    pesq = stoi = None

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"
AUD = RES / "audio"

FS = S.FS
L = 512
MU = 0.5
T_GEIGEL = 0.5
HANGOVER = 960            # 60 ms
STEADY = 2 * FS           # 2 s measurement windows
WORD_F = [15, 16, 17, 18, 19, 20, 21, 23, 27, 31]
MU_SWEEP = [0.05, 0.1, 0.25, 0.5, 1.0]

# colours: fixed order, one per entity (validated categorical slots)
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW, C_MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
FDKF_A = 0.9998           # Kalman state transition; chosen on scenario A (experiments/tune_kalman.py)
FDKF_SMOOTH = 0.8         # smoothing of the output power in the Kalman filter; chosen with FDKF_A
RES_GAMMA, RES_GMIN = 1.0, 0.1   # suppressor settings; chosen on scenario A
# full-covariance Kalman filter; chosen on scenario A (experiments/tune_kalman_full.py)
KF = {"p0": 1e-4, "q": 1e-14, "floor": 0.1}
F_DIVIDER = 18            # 19-bit coefficients, the shortest with < 0.5 dB loss
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def rnd(v):
    """Metric value at full precision. results.json stores 4 decimals (see rounded);
    summary.md rounds from the full-precision value, so no number is rounded twice."""
    return None if v is None else float(v)


def rounded(o, nd=4):
    """Copy of a nested results structure with every float rounded to nd decimals
    (values below 0.01 keep 6 significant digits instead)."""
    if isinstance(o, dict):
        return {k: rounded(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rounded(v, nd) for v in o]
    if isinstance(o, float):
        return float(f"{o:.6g}") if abs(o) < 0.01 else round(o, nd)
    return o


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


# --------------------------------------------------------------------------- A
def experiment_a():
    Lw, mu = 128, 0.1
    n = Lw * 150
    theory = 10 * np.log10(1 - mu * (2 - mu) / Lw)

    def case(seed):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(n) * 0.1
        h = S.synthetic_echo_path(Lw, delay_ms=0.25, seed=seed + 50)
        return x, np.convolve(x, h)[:n], h

    def mean_slope(step):
        vals = []
        for seed in range(4):
            x, d, h = case(seed)
            mis = nlms_float(x, d, Lw, mu=step, delta=1e-12, h_true=h, snapshot_every=1)["mis_db"]
            idx = np.where((mis < -10) & (mis > -80))[0]
            vals.append(np.polyfit(idx, mis[idx], 1)[0])
        return float(np.mean(vals))

    slope = mean_slope(mu)
    # the same check at the step size used for speech: the independence
    # assumption behind the formula is less accurate for large steps
    theory_05 = 10 * np.log10(1 - 0.5 * 1.5 / Lw)
    ratio_05 = mean_slope(0.5) / theory_05

    x, d, h = case(0)
    fl = nlms_float(x, d, Lw, mu=mu, delta=1e-12, h_true=h, snapshot_every=16)
    xq, dq = to_q15(x), to_q15(d)
    mu_q15 = int(round(mu * 32768))
    fx = {F: nlms_fixed(xq, dq, Lw, mu_q15=mu_q15, coef_frac_bits=F, h_true=h, snapshot_every=16)
          for F in (15, 23)}

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    t = fl["mis_n"] / FS
    ax.plot(t, theory * fl["mis_n"], color=INK2, linewidth=1.5, linestyle=(0, (4, 3)),
            label="Theory: 10·log10(1 − μ(2−μ)/L) per sample")
    ax.plot(t, fl["mis_db"], color=C_BLUE, linewidth=2, label="Float model")
    ax.plot(t, fx[23]["mis_db"], color=C_ORANGE, linewidth=2, label="Fixed-point, 24-bit coefficients")
    ax.plot(t, fx[15]["mis_db"], color=C_AQUA, linewidth=2, label="Fixed-point, 16-bit coefficients")
    ax.set_ylim(-130, 5)
    ax.set_xlim(0, t[-1])
    style(ax, "Time (s)", "Misalignment (dB)")
    ax.set_title("White-noise system identification (L = 128, μ = 0.1, no noise)",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_white_noise_convergence.png")
    plt.close(fig)

    tail = slice(-200, None)
    return {
        "L": Lw, "mu": mu,
        "theory_db_per_sample": round(float(theory), 6),
        "measured_db_per_sample_mean_of_4_seeds": round(slope, 6),
        "measured_over_theory": round(slope / theory, 3),
        "measured_over_theory_at_mu_0.5": round(float(ratio_05), 3),
        "fixed_floor_db": {f"F{F}": rnd(np.mean(fx[F]["mis_db"][tail])) for F in (15, 23)},
    }


# --------------------------------------------------------------------- B, C, D
def measure(sc, df, run):
    """All metrics for one run (signals real-valued, full scale = 1.0).

    run["e"] is the output. The echo left in the output is echo - run["y"]
    for a linear canceller, or run["res_echo"] when a suppressor follows.
    """
    a, b = sc["seg"]["double"]
    echo, near = sc["echo"], sc["near"]
    e = run["e"]
    left = run["res_echo"] if "res_echo" in run else echo - run["y"]
    frozen = run.get("frozen", np.zeros(len(e), dtype=bool))
    n, mis = run["mis_n"], run["mis_db"]
    st = slice(a - STEADY, a)
    dt = slice(a, b)
    end = slice(len(df) - STEADY, len(df))
    out = {
        "single_talk": {
            "erle_db": rnd(M.erle_db(df[st], e[st])),
            "echo_reduction_db": rnd(M.power_ratio_db(echo[st], left[st])),
            "misalignment_db_before_dt": rnd(np.interp(a - 1, n, mis)),
            "frozen_pct": rnd(100 * frozen[:a].mean()),
        },
        "double_talk": {
            "worst_misalignment_db": rnd(mis[(n >= a) & (n < b)].max()),
            "echo_reduction_db": rnd(M.power_ratio_db(echo[dt], left[dt])),
            "near_end_sdr_db": rnd(M.sqnr_db(near[dt], e[dt])),
            "frozen_pct": rnd(100 * frozen[dt].mean()),
        },
        "after_double_talk": {
            "echo_reduction_db_last_2s": rnd(M.power_ratio_db(echo[end], left[end])),
            "misalignment_db_final": rnd(mis[-1]),
        },
    }
    if pesq is not None:
        out["double_talk"]["pesq_wb"] = rnd(pesq(FS, near[dt], e[dt], "wb"))
        out["double_talk"]["stoi"] = round(float(stoi(near[dt], e[dt], FS)), 3)
    if "resets" in run:                       # full-covariance Kalman: its shadow filter
        out["shadow_filter"] = {"restarts": len(run["resets"]),
                                "longest_run_samples": int(run["max_run"])}
    return out


def kalman_runs(xf, df, h, echo):
    """Frequency-domain Kalman filter, alone and followed by the suppressor."""
    k = fdkf(xf, df, L=L, A=FDKF_A, smooth=FDKF_SMOOTH, h_true=h)
    G = res_gains(k["e"], xf, k["P"], k["block"], gamma=RES_GAMMA, g_min=RES_GMIN)
    with_res = {
        "e": apply_gains(k["e"], G, k["block"]),
        # the gains act linearly, so the echo left in the output can be tracked separately
        "res_echo": apply_gains(echo - k["y"], G, k["block"]),
        "mis_n": k["mis_n"], "mis_db": k["mis_db"],
        "mean_gain_db": rnd(20 * np.log10(np.mean(G))),
    }
    return k, with_res


def control_runs(xf, df, h, oracle, echo):
    """The adaptation-control variants compared in B and B2 (float models)."""
    k, kr = kalman_runs(xf, df, h, echo)
    return {
        "no_detector": nlms_float(xf, df, L, mu=MU, h_true=h),
        "geigel": nlms_float(xf, df, L, mu=MU, dtd_threshold=T_GEIGEL, hangover=HANGOVER, h_true=h),
        "residual_echo": nlms_float(xf, df, L, mu=MU, step_control="residual_echo", h_true=h),
        "kalman": k,
        "kalman_res": kr,
        "kalman_full": kalman_full(xf, df, L=L, h_true=h, **KF),
        "ideal_detector": nlms_float(xf, df, L, mu=MU, freeze_mask=oracle, h_true=h),
    }


def write_wav(name, x):
    wavfile.write(AUD / name, FS, to_q15(x))


def main():
    global RES, FIG, AUD
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results",
                    help="output folder, relative to the project root (default: results)")
    RES = ROOT / ap.parse_args().out
    FIG = RES / "figures"
    AUD = RES / "audio"
    for p in (FIG, AUD):
        p.mkdir(parents=True, exist_ok=True)

    res = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__},
        "A_white_noise": experiment_a(),
    }

    sc = S.double_talk_scenario(L=L)
    a, b = sc["seg"]["double"]
    N = len(sc["x"])
    xq, dq = to_q15(sc["x"]), to_q15(sc["d"])
    xf, df = xq / 32768.0, dq / 32768.0       # both models see the same quantised inputs
    h = sc["h"]
    oracle = np.zeros(N, dtype=bool)
    oracle[a:b] = True

    res["scenario"] = {
        "fs_hz": FS, "taps": L, "duration_s": rnd(N / FS),
        "double_talk_s": [a / FS, b / FS],
        "far_end_dbfs": rnd(10 * np.log10(np.mean(sc["x"] ** 2))),
        "near_end_dbfs_in_double_talk": rnd(10 * np.log10(np.mean(sc["near"][a:b] ** 2))),
        "echo_dbfs": rnd(10 * np.log10(np.mean(sc["echo"] ** 2))),
        "noise_dbfs": rnd(10 * np.log10(np.mean(sc["noise"] ** 2))),
        "path_gain_db": rnd(10 * np.log10(np.sum(h**2))),
        "erl_for_this_speech_db": rnd(M.power_ratio_db(sc["x"], sc["echo"])),
        "near_end_to_echo_db_in_double_talk": rnd(M.power_ratio_db(sc["near"][a:b], sc["echo"][a:b])),
    }
    unprocessed = {"near_end_sdr_db": rnd(M.sqnr_db(sc["near"][a:b], df[a:b]))}
    if pesq is not None:
        unprocessed["pesq_wb"] = rnd(pesq(FS, sc["near"][a:b], df[a:b], "wb"))
        unprocessed["stoi"] = round(float(stoi(sc["near"][a:b], df[a:b], FS)), 3)
    res["unprocessed_microphone_in_double_talk"] = unprocessed

    # ---- B: adaptation control (float), scenario A
    runs = control_runs(xf, df, h, oracle, sc["echo"])
    res["B_detectors_float"] = {k: measure(sc, df, r) for k, r in runs.items()}

    # ---- B2: hold-out scenario B
    sc_b = S.double_talk_scenario(L=L, **S.SCENARIO_B)
    ab, bb = sc_b["seg"]["double"]
    xf_b, df_b = to_q15(sc_b["x"]) / 32768.0, to_q15(sc_b["d"]) / 32768.0
    oracle_b = np.zeros(len(xf_b), dtype=bool)
    oracle_b[ab:bb] = True
    runs_b = control_runs(xf_b, df_b, sc_b["h"], oracle_b, sc_b["echo"])
    unproc_b = {"near_end_sdr_db": rnd(M.sqnr_db(sc_b["near"][ab:bb], df_b[ab:bb]))}
    if pesq is not None:
        unproc_b["pesq_wb"] = rnd(pesq(FS, sc_b["near"][ab:bb], df_b[ab:bb], "wb"))
        unproc_b["stoi"] = round(float(stoi(sc_b["near"][ab:bb], df_b[ab:bb], FS)), 3)
    res["B2_holdout"] = {
        "scenario": {"far_clip": S.SCENARIO_B["far_clip"], "near_clip": S.SCENARIO_B["near_clip"],
                     "echo_path_seed": S.SCENARIO_B["seed"], "duration_s": rnd(len(xf_b) / FS),
                     "double_talk_s": [ab / FS, bb / FS],
                     "near_end_to_echo_db_in_double_talk": rnd(
                         M.power_ratio_db(sc_b["near"][ab:bb], sc_b["echo"][ab:bb]))},
        "unprocessed_microphone_in_double_talk": unproc_b,
        "runs": {k: measure(sc_b, df_b, r) for k, r in runs_b.items()},
    }

    # ---- C: step-size sweep (float, Geigel)
    res["C_step_size_geigel"] = {}
    for mu in MU_SWEEP:
        r = runs["geigel"] if mu == MU else nlms_float(
            xf, df, L, mu=mu, dtd_threshold=T_GEIGEL, hangover=HANGOVER, h_true=h)
        res["C_step_size_geigel"][str(mu)] = measure(sc, df, r)

    # ---- D: word-length sweep (fixed, Geigel)
    ref = runs["geigel"]
    res["D_word_length"] = {}
    fixed_runs = {}
    for F in WORD_F:
        r = nlms_fixed(xq, dq, L, mu_q15=int(MU * 32768), coef_frac_bits=F,
                       dtd_threshold_q15=int(T_GEIGEL * 32768), hangover=HANGOVER, h_true=h)
        fixed_runs[F] = r
        e, y = r["e"] / 32768.0, r["y"] / 32768.0
        m = measure(sc, df, dict(r, e=e, y=y))
        res["D_word_length"][str(F)] = {
            "coefficient_bits": F + 1,
            "single_talk_erle_db": m["single_talk"]["erle_db"],
            "single_talk_echo_reduction_db": m["single_talk"]["echo_reduction_db"],
            "erle_loss_vs_float_db": rnd(res["B_detectors_float"]["geigel"]["single_talk"]["erle_db"]
                                        - m["single_talk"]["erle_db"]),
            "output_sqnr_vs_float_db": rnd(M.sqnr_db(ref["e"], e)),
            "misalignment_db_final": m["after_double_talk"]["misalignment_db_final"],
            "same_detector_decisions_as_float": bool(np.array_equal(r["frozen"], ref["frozen"])),
            "peak_bits": r["peak_bits"],
            "accumulator_worst_case_bits": F + 16 + int(np.ceil(np.log2(L))),
        }

    # ---- E: division methods (fixed, Geigel)
    res["E_divider"] = {"coefficient_bits": F_DIVIDER + 1}
    for dv in ("exact", "recip", "shift"):
        r = nlms_fixed(xq, dq, L, mu_q15=int(MU * 32768), coef_frac_bits=F_DIVIDER,
                       dtd_threshold_q15=int(T_GEIGEL * 32768), hangover=HANGOVER, divider=dv,
                       h_true=h)
        e, y = r["e"] / 32768.0, r["y"] / 32768.0
        m = measure(sc, df, dict(r, e=e, y=y))
        res["E_divider"][dv] = {
            "single_talk_erle_db": m["single_talk"]["erle_db"],
            "misalignment_db_before_dt": m["single_talk"]["misalignment_db_before_dt"],
            "double_talk_echo_reduction_db": m["double_talk"]["echo_reduction_db"],
            "misalignment_db_final": m["after_double_talk"]["misalignment_db_final"],
        }

    # ---- figure 2: double talk
    labels = {"geigel": ("NLMS + Geigel detector", C_BLUE), "no_detector": ("NLMS, no detector", C_ORANGE),
              "ideal_detector": ("NLMS + ideal detector (bound for NLMS)", C_AQUA),
              "kalman_res": ("Kalman filter (frequency domain) + suppression", C_YELLOW),
              "kalman_full": ("Kalman filter, full covariance", C_MAGENTA)}
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), dpi=200, sharex=True)
    for ax in axes:
        ax.axvspan(a / FS, b / FS, color="#f1f1f1", zorder=0)
    for k, (lab, col) in labels.items():
        r = runs[k]
        axes[0].plot(r["mis_n"] / FS, r["mis_db"], color=col, linewidth=2, label=lab)
        left = r["res_echo"] if "res_echo" in r else sc["echo"] - r["y"]
        c, er = M.windowed_ratio_db(sc["echo"], left, win=FS // 4, hop=FS // 8,
                                    min_num_power=10 ** (-60 / 10))
        axes[1].plot(c / FS, er, color=col, linewidth=2, label=lab)
    axes[0].axhline(0, color=INK2, linewidth=0.8)
    axes[1].axhline(0, color=INK2, linewidth=0.8)
    style(axes[0], None, "Misalignment (dB)")
    style(axes[1], "Time (s)", "Echo reduction (dB)")
    axes[0].set_title("Far-end speech only → double-talk (shaded) → far-end speech only",
                      color=INK, fontsize=11, loc="left")
    axes[1].set_title("Echo reduction per 0.25 s window; gaps = pauses in far-end speech (no echo to measure)",
                      color=INK2, fontsize=8.5, loc="left")
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="lower left", ncol=2,
                   bbox_to_anchor=(0, 1.08), borderaxespad=0)
    axes[1].set_xlim(0, N / FS)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_double_talk.png")
    plt.close(fig)

    # ---- figure 4: double-talk summary on both scenarios
    order = [("geigel", "NLMS\n+ Geigel"), ("residual_echo", "NLMS +\nresidual\necho step"),
             ("kalman", "Kalman\n(freq.)"), ("kalman_res", "Kalman\n(freq.)\n+ RES"),
             ("kalman_full", "Kalman\n(full)"),
             ("ideal_detector", "NLMS\n+ ideal\ndetector")]
    xs = np.arange(len(order))
    wbar = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), dpi=200)
    for i, (key, title, top) in enumerate((("echo_reduction_db", "Echo reduction in double-talk (dB)", 60),
                                            ("pesq_wb", "Near-end PESQ score in double-talk (wideband, max ≈ 4.6)", 5.4))):
        ax = axes[i]
        va = [res["B_detectors_float"][k]["double_talk"].get(key) for k, _ in order]
        vb = [res["B2_holdout"]["runs"][k]["double_talk"].get(key) for k, _ in order]
        if any(v is None for v in va + vb):
            ax.text(0.5, 0.5, "PESQ not installed", ha="center", transform=ax.transAxes, color=INK2)
            continue
        ax.bar(xs - wbar / 2 - 0.01, va, wbar, color=C_BLUE, label="Scenario A")
        ax.bar(xs + wbar / 2 + 0.01, vb, wbar, color=C_ORANGE, label="Scenario B (hold-out)")
        if key == "pesq_wb":
            ua = res["unprocessed_microphone_in_double_talk"]["pesq_wb"]
            ax.axhline(ua, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)),
                       label="Unprocessed microphone (A)")
            ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper left", ncol=3,
                      columnspacing=1.0, handlelength=1.6)
            ax.set_yticks([0, 1, 2, 3, 4])
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels([t for _, t in order], fontsize=7.5)
        ax.set_ylim(min(-8, min(va + vb) - 2) if key == "echo_reduction_db" else 0, top)
        style(ax)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_double_talk_methods.png")
    plt.close(fig)

    # ---- figure 3: word length
    bits = [F + 1 for F in WORD_F]
    erle = [res["D_word_length"][str(F)]["single_talk_erle_db"] for F in WORD_F]
    sqnr = [res["D_word_length"][str(F)]["output_sqnr_vs_float_db"] for F in WORD_F]
    erle_float = res["B_detectors_float"]["geigel"]["single_talk"]["erle_db"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), dpi=200)
    axes[0].axhline(erle_float, color=INK2, linewidth=1.5, linestyle=(0, (4, 3)))
    axes[0].text(bits[-1], erle_float + 0.8, f"float model {erle_float:.1f} dB", color=INK2,
                 fontsize=8.5, ha="right", va="bottom")
    axes[0].plot(bits, erle, color=C_BLUE, linewidth=2, marker="o", markersize=5)
    axes[1].plot(bits, sqnr, color=C_BLUE, linewidth=2, marker="o", markersize=5)
    style(axes[0], "Coefficient word length (bits)", "Single-talk ERLE (dB)")
    style(axes[1], "Coefficient word length (bits)", "Output SQNR vs float (dB)")
    for ax, top in zip(axes, (40, 80)):
        ax.set_xticks([16, 20, 24, 28, 32])
        ax.set_ylim(0, top)
    axes[0].set_title("Echo cancellation", color=INK, fontsize=10.5, loc="left")
    axes[1].set_title("Agreement with the float model", color=INK, fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_word_length.png")
    plt.close(fig)

    # ---- audio (16-bit, 16 kHz)
    write_wav("01_far_end.wav", sc["x"])
    write_wav("02_microphone.wav", sc["d"])
    write_wav("03_near_end_reference.wav", sc["near"])
    write_wav("04_out_float_no_detector.wav", runs["no_detector"]["e"])
    write_wav("05_out_float_geigel.wav", runs["geigel"]["e"])
    write_wav("06_out_float_ideal_detector.wav", runs["ideal_detector"]["e"])
    wavfile.write(AUD / "07_out_fixed_24bit_geigel.wav", FS, fixed_runs[23]["e"])
    wavfile.write(AUD / "08_out_fixed_16bit_geigel.wav", FS, fixed_runs[15]["e"])
    write_wav("09_out_float_residual_echo_step.wav", runs["residual_echo"]["e"])
    write_wav("10_out_kalman.wav", runs["kalman"]["e"])
    write_wav("11_out_kalman_res.wav", runs["kalman_res"]["e"])
    # the far-end voice alone: at the microphone, and what each method leaves of it
    # (same scale as the microphone, so the tracks can be compared by ear)
    write_wav("12_echo_at_microphone.wav", sc["echo"])
    write_wav("13_echo_left_geigel.wav", sc["echo"] - runs["geigel"]["y"])
    write_wav("14_echo_left_kalman_res.wav", runs["kalman_res"]["res_echo"])
    write_wav("15_echo_left_ideal_detector.wav", sc["echo"] - runs["ideal_detector"]["y"])
    write_wav("16_out_kalman_full.wav", runs["kalman_full"]["e"])
    write_wav("17_echo_left_kalman_full.wav", sc["echo"] - runs["kalman_full"]["y"])

    (RES / "results.json").write_text(json.dumps(rounded(res), indent=2, ensure_ascii=False) + "\n")
    (RES / "summary.md").write_text(summary_md(res))
    print(summary_md(res))


def summary_md(res):
    def f(v, nd=1):
        # round half up from the stored value (repr keeps its decimal digits), no "-0.0"
        if v is None:
            return "n/a"
        q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
        return str(q.copy_abs() if q == 0 else q)

    out = ["# Results summary (generated by experiments/run_all.py)", ""]
    A = res["A_white_noise"]
    out += [f"White noise, L={A['L']}, mu={A['mu']}: measured {A['measured_db_per_sample_mean_of_4_seeds']:.5f} "
            f"dB/sample, theory {A['theory_db_per_sample']:.5f} dB/sample, ratio {A['measured_over_theory']:.3f} "
            f"(ratio at mu=0.5: {A['measured_over_theory_at_mu_0.5']:.3f}); "
            f"fixed-point floor F=15: {f(A['fixed_floor_db']['F15'])} dB, F=23: {f(A['fixed_floor_db']['F23'])} dB", ""]
    sc = res["scenario"]
    out += ["Scenario: " + ", ".join(f"{k}={v}" for k, v in rounded(sc, 3).items()), ""]
    u = res["unprocessed_microphone_in_double_talk"]
    hdr = ("| run | ST ERLE | ST echo red. | mis before DT | DT worst mis | DT echo red. | DT PESQ | DT STOI | "
           "after: echo red. | final mis | frozen ST/DT % |")
    sep = "|---|---|---|---|---|---|---|---|---|---|---|"

    def row(name, m):
        s, d, e = m["single_talk"], m["double_talk"], m["after_double_talk"]
        return (f"| {name} | {f(s['erle_db'])} | {f(s['echo_reduction_db'])} | {f(s['misalignment_db_before_dt'])} | "
                f"{f(d['worst_misalignment_db'])} | {f(d['echo_reduction_db'])} | {f(d.get('pesq_wb'), 2)} | "
                f"{f(d.get('stoi'), 3)} | {f(e['echo_reduction_db_last_2s'])} | {f(e['misalignment_db_final'])} | "
                f"{f(s['frozen_pct'], 0)}/{f(d['frozen_pct'], 0)} |")

    out += ["## B. Detectors (float, mu=0.5)", "", hdr, sep]
    out += [f"| unprocessed microphone | | | | | 0.0 | {f(u.get('pesq_wb'), 2)} | {f(u.get('stoi'), 3)} | | | |"]
    out += [row(k, m) for k, m in res["B_detectors_float"].items()]
    B2 = res["B2_holdout"]
    ub = B2["unprocessed_microphone_in_double_talk"]
    out += ["", "## B2. Hold-out scenario B (float, mu=0.5; nothing tuned on it)", "",
            "Scenario: " + ", ".join(f"{k}={v}" for k, v in rounded(B2["scenario"], 3).items()), "", hdr, sep]
    out += [f"| unprocessed microphone | | | | | 0.0 | {f(ub.get('pesq_wb'), 2)} | {f(ub.get('stoi'), 3)} | | | |"]
    out += [row(k, m) for k, m in B2["runs"].items()]
    out += ["", "## C. Step size with Geigel (float)", "", hdr, sep]
    out += [row(f"mu={k}", m) for k, m in res["C_step_size_geigel"].items()]
    out += ["", "## D. Coefficient word length (fixed, Geigel, mu=0.5)", "",
            "| bits | ST ERLE | ST echo red. | ERLE loss vs float | output SQNR vs float | final mis | "
            "same detector decisions | peak acc bits (worst case) | peak g bits | peak update bits |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for k, m in res["D_word_length"].items():
        pb = m["peak_bits"]
        out += [f"| {m['coefficient_bits']} | {f(m['single_talk_erle_db'])} | {f(m['single_talk_echo_reduction_db'])} | "
                f"{f(m['erle_loss_vs_float_db'])} | {f(m['output_sqnr_vs_float_db'])} | {f(m['misalignment_db_final'])} | "
                f"{m['same_detector_decisions_as_float']} | {pb['acc']} ({m['accumulator_worst_case_bits']}) | "
                f"{pb['g']} | {pb['update']} |"]
    E = res["E_divider"]
    out += ["", f"## E. Division methods (fixed, {E['coefficient_bits']}-bit coefficients, Geigel)", "",
            "| divider | ST ERLE | mis before DT | DT echo red. | final mis |", "|---|---|---|---|---|"]
    for dv in ("exact", "recip", "shift"):
        v = E[dv]
        out += [f"| {dv} | {f(v['single_talk_erle_db'])} | {f(v['misalignment_db_before_dt'])} | "
                f"{f(v['double_talk_echo_reduction_db'])} | {f(v['misalignment_db_final'])} |"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
