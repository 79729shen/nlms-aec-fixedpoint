"""Choice of p0, q and floor for the full-covariance Kalman filter (README section 6).

Scenario A only, as in tune_kalman.py; scenario B is not used. The grid is

    p0    (initial coefficient variance)       1e-5, 1e-4, 1e-3, 1e-2
    q     (process noise per sample)           0, 1e-14, 1e-13, 1e-12
    floor (lower limit of the near-end
           power as a fraction of the output)  0.01, 0.1

32 settings. For each one it prints double-talk echo reduction, near-end
PESQ, single-talk echo reduction (4-6 s), echo reduction in the last 2 s,
misalignment just before double-talk and how often the shadow filter
restarted the Kalman filter (the echo path does not change in scenario A).

Rule: q = 0 is excluded (the filter then stops learning for good; a small q
keeps P positive and lets the filter follow slow changes). The misalignment
before double-talk must be below -15 dB: the filter has to be close to the
true echo path, not only cancel the echo of this one talker. Among the
settings left, take the largest double-talk echo reduction with PESQ >= 4.0
and single-talk echo reduction >= 35 dB.

Usage: python -m experiments.tune_kalman_full   (about seven minutes)
"""

from __future__ import annotations

import itertools
import os
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from aec import metrics as M  # noqa: E402
from aec import signals as S  # noqa: E402
from aec import to_q15  # noqa: E402
from aec.kalman_full import kalman_full  # noqa: E402
from experiments.run_all import FS, L, STEADY, pesq  # noqa: E402

P0_VALUES = (1e-5, 1e-4, 1e-3, 1e-2)
Q_VALUES = (0.0, 1e-14, 1e-13, 1e-12)
FLOOR_VALUES = (0.01, 0.1)


def measure(setting):
    p0, q, floor = setting
    sc = S.double_talk_scenario(L=L)
    a, b = sc["seg"]["double"]
    n = len(sc["x"])
    xf, df = to_q15(sc["x"]) / 32768.0, to_q15(sc["d"]) / 32768.0
    k = kalman_full(xf, df, L=L, p0=p0, q=q, floor=floor, h_true=sc["h"])
    left = sc["echo"] - k["y"]
    return {
        "p0": p0, "q": q, "floor": floor,
        "dt": M.power_ratio_db(sc["echo"][a:b], left[a:b]),
        "pesq": pesq(FS, sc["near"][a:b], k["e"][a:b], "wb") if pesq is not None else float("nan"),
        "st": M.power_ratio_db(sc["echo"][a - STEADY:a], left[a - STEADY:a]),
        "end": M.power_ratio_db(sc["echo"][n - STEADY:], left[n - STEADY:]),
        "mis": float(k["mis_db"][k["mis_n"] < a][-1]),
        "resets": len(k["resets"]),
    }


def main():
    with Pool(2) as pool:
        rows = pool.map(measure, list(itertools.product(P0_VALUES, Q_VALUES, FLOOR_VALUES)))
    print("scenario A")
    print("   p0      q    floor | double-talk  PESQ  single-talk  last 2 s  misalignment  restarts")
    for r in rows:
        print(f"  {r['p0']:.0e}  {r['q']:.0e}  {r['floor']:<4} |   {r['dt']:5.1f} dB   {r['pesq']:.2f}    {r['st']:5.1f} dB  "
              f"{r['end']:5.1f} dB     {r['mis']:6.1f} dB      {r['resets']}")
    ok = [r for r in rows if r["q"] > 0 and r["mis"] <= -15.0 and r["pesq"] >= 4.0 and r["st"] >= 35.0]
    best = max(ok, key=lambda r: r["dt"])
    print(f"chosen ({best['p0']:.0e}, {best['q']:.0e}, {best['floor']})")


if __name__ == "__main__":
    main()
