"""Can more tuning still help? (README section 5)

Scenario A only, as in tune_kalman.py. It sweeps the Kalman filter settings
around the chosen ones together with the two settings of the residual echo
suppressor:

    A (state transition)       0.9997, 0.9998, 0.9999
    smoothing of output power  0.7, 0.8, 0.85
    gamma (suppressor)         1, 1.5, 2, 3
    g_min (gain floor)         0.1, 0.056, 0.032, 0.018, 0.01  (-20 ... -40 dB)

180 settings in all. For each one it measures double-talk echo reduction,
near-end PESQ, single-talk echo reduction (4-6 s) and echo reduction in the
last 2 s, and applies the same rule as tune_kalman.py (largest double-talk
echo reduction with PESQ >= 4.0 and single-talk echo reduction >= 35 dB).
It prints that setting, the best setting without the PESQ limit, and the
settings in use, and repeats the comparison on scenario B (not used for
choosing).

Usage: python -m experiments.tune_joint   (about two minutes)
"""

from __future__ import annotations

import itertools

from aec import metrics as M
from aec import signals as S
from aec import to_q15
from aec.fdkf import fdkf
from aec.res import apply_gains, res_gains
from experiments.run_all import FDKF_A, FDKF_SMOOTH, FS, L, RES_GAMMA, RES_GMIN, STEADY, pesq

A_VALUES = (0.9997, 0.9998, 0.9999)
SMOOTH_VALUES = (0.7, 0.8, 0.85)
GAMMA_VALUES = (1.0, 1.5, 2.0, 3.0)
GMIN_VALUES = (0.1, 0.056, 0.032, 0.018, 0.01)


def prepare(sc):
    a, b = sc["seg"]["double"]
    n = len(sc["x"])
    return {"xf": to_q15(sc["x"]) / 32768.0, "df": to_q15(sc["d"]) / 32768.0,
            "echo": sc["echo"], "near": sc["near"],
            "st": slice(a - STEADY, a), "dt": slice(a, b), "end": slice(n - STEADY, n)}


def measure(p, k, gamma, g_min):
    """(double-talk echo red., PESQ, single-talk echo red., last 2 s) in dB / MOS."""
    G = res_gains(k["e"], p["xf"], k["P"], k["block"], gamma=gamma, g_min=g_min)
    e = apply_gains(k["e"], G, k["block"])
    left = apply_gains(p["echo"] - k["y"], G, k["block"])
    dt, st, end = p["dt"], p["st"], p["end"]
    return (M.power_ratio_db(p["echo"][dt], left[dt]),
            pesq(FS, p["near"][dt], e[dt], "wb") if pesq is not None else float("nan"),
            M.power_ratio_db(p["echo"][st], left[st]),
            M.power_ratio_db(p["echo"][end], left[end]))


def show(label, key, r):
    A, sm, gamma, g_min = key
    print(f"  {label:<26} A={A:.4f} smoothing={sm:.2f} gamma={gamma:.1f} g_min={g_min:.3f}: "
          f"double-talk {r[0]:.1f} dB, PESQ {r[1]:.2f}, single-talk {r[2]:.1f} dB, last 2 s {r[3]:.1f} dB")


def main():
    pa = prepare(S.double_talk_scenario(L=L))
    rows = {}
    for A, sm in itertools.product(A_VALUES, SMOOTH_VALUES):
        k = fdkf(pa["xf"], pa["df"], L=L, A=A, smooth=sm)
        for gamma, g_min in itertools.product(GAMMA_VALUES, GMIN_VALUES):
            rows[(A, sm, gamma, g_min)] = measure(pa, k, gamma, g_min)
    current = (FDKF_A, FDKF_SMOOTH, RES_GAMMA, RES_GMIN)
    ok = {key: r for key, r in rows.items() if r[1] >= 4.0 and r[2] >= 35.0}
    rule = max(ok, key=lambda key: ok[key][0])
    loudest = max(rows, key=lambda key: rows[key][0])
    print(f"scenario A, {len(rows)} settings")
    show("in use", current, rows[current])
    show("rule of tune_kalman.py", rule, rows[rule])
    show("largest echo reduction", loudest, rows[loudest])

    pb = prepare(S.double_talk_scenario(L=L, **S.SCENARIO_B))
    print("scenario B (not used for choosing)")
    for label, key in (("in use", current), ("rule of tune_kalman.py", rule),
                       ("largest echo reduction", loudest)):
        k = fdkf(pb["xf"], pb["df"], L=L, A=key[0], smooth=key[1])
        show(label, key, measure(pb, k, key[2], key[3]))


if __name__ == "__main__":
    main()
