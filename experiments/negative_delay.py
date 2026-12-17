"""The two recordings whose loopback arrives after the echo (negative delay).

    python -m experiments.negative_delay

experiments/measure_delays.py found two test recordings in which the
microphone picks up the echo 21 and 42 ms before the loopback (the reference
the canceller gets) shows the same sound. The streaming canceller only looks
for positive delays, so it never locks on them and passes the microphone
through.

The usual fix is in the system: capture the loopback earlier. This script
tests the fallback inside the algorithm: delay the microphone by 50 ms before
the canceller, so the reference comes first again. The output is moved back
by the same 50 ms before scoring, so the scores compare only the echo
removal; in a product the call would carry 50 ms of extra latency.

Writes results/negative_delay.json and prints a table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aec import realtime as RT  # noqa: E402
from experiments import real_device as RD  # noqa: E402
from experiments.aecmos_np import AECMOS, scored_part  # noqa: E402

FS = 16000
MIC_DELAY_MS = 50


def main():
    delays = json.loads((ROOT / "results" / "device_delays.json").read_text())["per_clip"]
    neg = [r for r in delays if r["scenario"] != "nearend-singletalk" and r["confidence"] >= 18 and r["delay_ms"] < 0]
    mos = AECMOS()
    rows = []
    for r in sorted(neg, key=lambda r: -r["delay_ms"]):
        x, d = RD.load(r["name"])
        n = len(d)
        part, tt = scored_part(r["scenario"], n)
        e_now, ec_now = RT.run(x, d)
        D = MIC_DELAY_MS * FS // 1000
        e_del, ec_del = RT.run(x, np.concatenate([np.zeros(D), d])[:n])
        e_del = np.concatenate([e_del[D:], np.zeros(D)])
        now = mos.score(tt, x[part], d[part], e_now[part])
        fix = mos.score(tt, x[part], d[part], e_del[part])
        rows.append({"name": r["name"], "scenario": r["scenario"], "split": r["split"], "measured_delay_ms": r["delay_ms"],
                     "now": {"locked": ec_now.delay_est.delay is not None, "echo_mos": now[0], "other_mos": now[1]},
                     "mic_delayed": {"mic_delay_ms": MIC_DELAY_MS, "locked": ec_del.delay_est.delay is not None,
                                     "echo_mos": fix[0], "other_mos": fix[1]}})
    (ROOT / "results" / "negative_delay.json").write_text(json.dumps(rows, indent=1))
    print(f"{'recording':>14s} {'delay':>8s} | {'now: lock / echo / other':>26s} | {'mic +50 ms: lock / echo / other':>32s}")
    for r in rows:
        a, b = r["now"], r["mic_delayed"]
        print(f"{r['name'][-14:]:>14s} {r['measured_delay_ms']:6.1f}ms | {str(a['locked']):>6s} {a['echo_mos']:6.2f} {a['other_mos']:6.2f}"
              f"      | {str(b['locked']):>6s} {b['echo_mos']:6.2f} {b['other_mos']:6.2f}")


if __name__ == "__main__":
    main()
