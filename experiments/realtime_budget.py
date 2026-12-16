"""Compute and memory budget of the streaming canceller (aec/realtime.py).

    python -m experiments.realtime_budget

FFT work is counted, not guessed: every scipy.fft call made while a real
recording is processed is recorded with its size. A real FFT of N points is
costed at 2.5 N log2(N) floating-point operations (the usual split-radix
estimate); element-wise work is costed per frequency bin from the code.
Memory is the sum of all state arrays of one float32 canceller after it has
processed a whole recording (so every lazily created buffer is counted).
Prints a table and writes results/realtime_budget.json.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.fft as sfft

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aec import realtime as RT  # noqa: E402

FS, B = 16000, 128
CLIP = "farend-singletalk_00113069-3e44-460a-be8d-9c252979a801"


def fft_flops(n):
    return 2.5 * n * np.log2(n)


def count_ffts(x, d):
    calls = Counter()
    orig = {k: getattr(sfft, k) for k in ("rfft", "irfft")}

    def wrap(kind):
        def f(a, n=None, axis=-1, **kw):
            a = np.asarray(a)
            size = n if n is not None else (a.shape[axis] if kind == "rfft" else 2 * (a.shape[axis] - 1))
            rows = int(np.prod(a.shape)) // a.shape[axis]
            calls[(kind, size)] += rows
            return orig[kind](a, n=n, axis=axis, **kw)
        return f

    for k in orig:
        setattr(RT.sfft, k, wrap(k))
    try:
        _, ec = RT.run(x, d, dtype="float32")
    finally:
        for k, v in orig.items():
            setattr(RT.sfft, k, v)
    return calls, ec


def state_bytes(obj, seen=None):
    seen = set() if seen is None else seen
    total = 0
    for v in vars(obj).values():
        if isinstance(v, np.ndarray) and id(v) not in seen:
            seen.add(id(v))
            total += v.nbytes
        elif isinstance(v, (RT.DelayEstimator, RT.FDKF, RT.ResidualSuppressor)):
            total += state_bytes(v, seen)
    return total


def main():
    z = np.load(ROOT / "data" / "aec_challenge" / "clips16" / f"{CLIP}.npz")
    x, d = z["lpb"].astype(np.float64), z["mic"].astype(np.float64)
    blocks = -(-len(d) // B) + 1
    calls, ec = count_ffts(x, d)
    sec = len(d) / FS
    fft_rate = {f"{k}_{n}": v / sec for (k, n), v in sorted(calls.items())}
    fft_mflops = sum(v * fft_flops(n) for (k, n), v in calls.items()) / sec / 1e6
    delay_mflops = sum(v * fft_flops(n) for (k, n), v in calls.items() if n > 4096) / sec / 1e6
    nbin, Pn = B // 2 + 1, ec.aec.Pn
    # element-wise work per block, in floating-point operations, read off the code:
    #   per partition and bin: Kalman filtering 8 (one complex multiply-add), Kalman update 30,
    #   shadow filtering 8, shadow update 10
    #   per bin: output-power smoothing and gain of the Kalman filter 10, suppressor 40
    #   decimation for the delay estimator: 2 biquads x 2 signals x 128 samples x 9
    elem_per_block = Pn * nbin * (8 + 30 + 8 + 10) + nbin * (10 + 40) + 2 * 2 * B * 9
    elem_mflops = elem_per_block * FS / B / 1e6
    total = fft_mflops + elem_mflops
    nlms_mmac = 2 * 512 * FS / 1e6
    kalman_full_mmac = 1.5 * 512 ** 2 * FS / 1e6
    # Python speed (for reference only; a product runs compiled code)
    t = time.perf_counter()
    RT.run(x, d, dtype="float32")
    rtf = (time.perf_counter() - t) / sec
    mem = state_bytes(ec)                        # after a whole recording: every buffer allocated
    # buffers that exist only because the latency may be up to 1 s: far-end history and the
    # delay estimator's 2 s windows and cross-spectrum
    delay_mem = ec.hist.nbytes + sum(v.nbytes for v in vars(ec.delay_est).values() if isinstance(v, np.ndarray))
    out = {
        "clip": CLIP, "seconds": sec, "block_samples": B, "latency_ms": {"block": 8.0, "overlap_add": 8.0},
        "fft_calls_per_second": fft_rate, "fft_mflops": fft_mflops,
        "of_which_delay_estimator_mflops": delay_mflops, "elementwise_mflops": elem_mflops,
        "total_mflops": total, "state_memory_kib_float32": mem / 1024,
        "of_which_delay_buffers_kib": delay_mem / 1024, "canceller_and_suppressor_kib": (mem - delay_mem) / 1024,
        "compare": {"time_domain_nlms_512_mmac_per_s": nlms_mmac,
                    "full_covariance_kalman_512_mmac_per_s": kalman_full_mmac},
        "python_realtime_factor_float32": rtf,
        "notes": "Delay estimation runs every 0.25 s; after lock it can run every 1 s (a quarter of its cost).",
    }
    (ROOT / "results" / "realtime_budget.json").write_text(json.dumps(out, indent=1))
    print(f"FFT work        {fft_mflops:6.1f} MFLOP/s  (delay estimator {delay_mflops:.1f})")
    print(f"element-wise    {elem_mflops:6.1f} MFLOP/s")
    print(f"total           {total:6.1f} MFLOP/s")
    print(f"state memory    {mem / 1024:6.1f} KiB (float32), of which {delay_mem / 1024:.1f} KiB for up to 1 s of latency")
    print(f"latency         8 ms block + 8 ms overlap-add")
    print(f"for comparison: time-domain NLMS 512 taps {nlms_mmac:.1f} MMAC/s, "
          f"full-covariance Kalman {kalman_full_mmac:.0f} MMAC/s")
    print(f"Python, float32: {rtf:.3f} x real time")
    for k, v in fft_rate.items():
        print(f"   {k:14s} {v:8.1f} calls/s")


if __name__ == "__main__":
    main()
