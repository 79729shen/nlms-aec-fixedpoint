"""Does a different Geigel threshold fix double-talk? (README section 3)

Runs NLMS + Geigel detector on scenarios A and B for several thresholds T and
prints, per threshold: single-talk ERLE, double-talk echo reduction, near-end
PESQ (if the pesq package is installed) and how often adaptation was frozen.

Usage: python -m experiments.geigel_threshold   (about 15 seconds)
"""

from __future__ import annotations

from aec import metrics as M
from aec import nlms_float, to_q15
from aec import signals as S
from experiments.run_all import FS, HANGOVER, L, MU, STEADY, pesq

THRESHOLDS = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.125)


def main():
    for name, kw in (("A", {}), ("B (hold-out)", S.SCENARIO_B)):
        sc = S.double_talk_scenario(L=L, **kw)
        a, b = sc["seg"]["double"]
        xf, df = to_q15(sc["x"]) / 32768.0, to_q15(sc["d"]) / 32768.0
        echo, near = sc["echo"], sc["near"]
        st, dt = slice(a - STEADY, a), slice(a, b)
        print(f"Scenario {name}")
        print("      T  single-talk ERLE (dB)  double-talk echo red. (dB)  double-talk PESQ  "
              "frozen in single talk / double talk (%)")
        for T in THRESHOLDS:
            r = nlms_float(xf, df, L, mu=MU, dtd_threshold=T, hangover=HANGOVER)
            left = echo - r["y"]
            q = f"{pesq(FS, near[dt], r['e'][dt], 'wb'):.2f}" if pesq is not None else "n/a"
            print(f"  {T:5.3f}  {M.erle_db(df[st], r['e'][st]):21.1f}  "
                  f"{M.power_ratio_db(echo[dt], left[dt]):26.1f}  {q:>16s}  "
                  f"{100 * r['frozen'][:a].mean():18.0f} / {100 * r['frozen'][dt].mean():.0f}")
        print()


if __name__ == "__main__":
    main()
