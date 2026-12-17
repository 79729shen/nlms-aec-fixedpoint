"""Measure the loudspeaker -> microphone delay of every real recording.

    python -m experiments.measure_delays

For each of the 200 recordings in experiments/real_device_clips.json, the
delay is measured offline from its own loopback (what the loudspeaker played)
and microphone signals: GCC-PHAT over the whole recording at 16 kHz, searching
-100 ms to +1500 ms (wider than the streaming canceller's 1 s limit, so a longer
delay would show up). Confidence is the correlation peak divided by the mean
absolute correlation. The same measurement on the first and the second half of
each recording shows whether the delay moves during a recording.

The measurement is then compared with what the streaming canceller's online
estimator locked onto (results/real_device.json), as an independent check.

The challenge does not say which recordings come from the same device, so the
unit here is the recording, not the device. Recordings whose file names share
an ID are compared to see whether a delay could be measured once and reused.

Writes results/device_delays.json and results/figures/fig6_device_delays.png.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from experiments import real_device as RD  # noqa: E402

FS = 16000
LO, HI = -int(0.1 * FS), int(1.5 * FS)
CONF_MIN = 18.0
FILTER_MS = 512 / FS * 1000


def gcc(x, d):
    n = min(len(x), len(d))
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    R = np.fft.rfft(d[:n], nfft) * np.conj(np.fft.rfft(x[:n], nfft))
    r = np.fft.irfft(R / (np.abs(R) + 1e-12), nfft)
    lags = np.r_[np.arange(LO, 0), np.arange(0, HI)]
    seg = np.r_[r[LO:], r[:HI]]
    k = int(np.argmax(seg))
    return lags[k] / FS * 1000, float(seg[k] / (np.mean(np.abs(seg)) + 1e-30))


def file_id(name):
    """Recording ID in the file name (the scenario prefix and the movement suffix removed)."""
    return re.sub(r"^(farend-singletalk|doubletalk|nearend-singletalk)_", "", name).replace("_mv", "")


def same_id(ok):
    """Recordings whose file names share an ID: do they share a delay?"""
    groups = {}
    for r in ok:
        groups.setdefault(file_id(r["name"]), []).append(r["delay_ms"])
    spread = [max(v) - min(v) for v in groups.values() if len(v) > 1]
    return {"ids": len(groups), "ids_with_several_recordings": len(spread),
            "spread_over_4ms": int(np.sum(np.array(spread) > 4)), "spread_median_ms": float(np.median(spread)),
            "spread_max_ms": float(np.max(spread))}


def main():
    online = {}
    for row in json.loads((ROOT / "results" / "real_device.json").read_text())["per_clip"]:
        if row["system"] == "ours":
            online[row["name"]] = row["delay_ms"]
    rows = []
    for c in RD.clips():
        x, d = RD.load(c["name"])
        n = min(len(x), len(d))
        full, conf = gcc(x, d)
        h1, c1 = gcc(x[: n // 2], d[: n // 2])
        h2, c2 = gcc(x[n // 2:n], d[n // 2:n])
        rows.append({"name": c["name"], "scenario": c["scenario"], "movement": c["movement"], "split": c["split"],
                     "delay_ms": full, "confidence": conf, "first_half_ms": h1, "first_half_conf": c1,
                     "second_half_ms": h2, "second_half_conf": c2, "online_ms": online.get(c["name"])})
    echo = [r for r in rows if r["scenario"] != "nearend-singletalk"]
    nst = [r for r in rows if r["scenario"] == "nearend-singletalk"]
    ok = [r for r in echo if r["confidence"] >= CONF_MIN]
    dl = np.array([r["delay_ms"] for r in ok])
    both = [r for r in ok if r["first_half_conf"] >= CONF_MIN and r["second_half_conf"] >= CONF_MIN]
    drift = np.array([abs(r["second_half_ms"] - r["first_half_ms"]) for r in both])
    cmp_ = [r for r in ok if r["online_ms"] is not None]
    diff = np.array([abs(r["online_ms"] - r["delay_ms"]) for r in cmp_])
    summary = {
        "recordings": len(rows), "with_echo": len(echo), "near_end_only": len(nst),
        "confidence_threshold": CONF_MIN,
        "measured": len(ok), "not_measurable": [r["name"] for r in echo if r["confidence"] < CONF_MIN],
        "near_end_only_max_confidence": max(r["confidence"] for r in nst),
        "delay_ms": {"min": float(dl.min()), "p10": float(np.percentile(dl, 10)), "median": float(np.median(dl)),
                     "p90": float(np.percentile(dl, 90)), "max": float(dl.max())},
        "longer_than_filter": int(np.sum(dl > FILTER_MS)), "filter_ms": FILTER_MS,
        "longer_than_1s": int(np.sum(dl > 1000)), "negative": int(np.sum(dl < 0)),
        "halves_measured": len(both),
        "halves_shift_ms": {"median": float(np.median(drift)), "max": float(drift.max()),
                            "over_1ms": int(np.sum(drift > 1)), "over_4ms": int(np.sum(drift > 4))},
        "halves_shift_over_1ms_with_movement": int(sum(1 for r in both if abs(r["second_half_ms"] - r["first_half_ms"]) > 1 and r["movement"])),
        "negative_ms": sorted(round(r["delay_ms"], 1) for r in ok if r["delay_ms"] < 0),
        "same_file_id": same_id(ok),
        "online_compared": len(cmp_),
        "online_minus_offline_abs_ms": {"median": float(np.median(diff)), "max": float(diff.max()),
                                        "within_4ms": int(np.sum(diff <= 4))},
    }
    (ROOT / "results" / "device_delays.json").write_text(json.dumps({"summary": summary, "per_clip": rows}, indent=1))

    fig, ax = plt.subplots(figsize=(8.8, 3.0), dpi=200)
    bins = np.arange(-50, max(800, dl.max() + 25), 25)
    counts, _, _ = ax.hist(dl, bins=bins, color="#257de0", edgecolor="white", linewidth=0.8)
    top = counts.max() * 1.25
    ax.set_ylim(0, top)
    ax.axvline(FILTER_MS, color="#f47230", linewidth=1.6)
    ax.text(FILTER_MS + 30, top * 0.9, f"orange line: a 512-tap filter covers {FILTER_MS:.0f} ms", color="#666666", fontsize=8.5)
    ax.set_xlabel("loudspeaker -> microphone delay, measured from each recording (ms)", color="#666666", fontsize=9)
    ax.set_ylabel("recordings", color="#666666", fontsize=9)
    ax.set_title(f"Measured delay of {len(ok)} real recordings with echo (AEC Challenge)", color="#191919", fontsize=10, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#e7e7e7")
    ax.tick_params(colors="#666666", labelsize=8.5, length=0)
    ax.grid(True, axis="y", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig6_device_delays.png")
    plt.close(fig)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
