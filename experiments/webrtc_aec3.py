"""WebRTC AEC3 (Google's echo canceller in Chrome and WebRTC) as an industry reference.

Called through the LiveKit Python SDK (pip install livekit), whose
AudioProcessingModule wraps WebRTC's audio processing module. Only echo
cancellation is switched on (no noise suppression, high-pass filter or gain
control), with the SDK's default settings: no tuning for these devices.
"""

from __future__ import annotations

import numpy as np


def available() -> bool:
    try:
        import livekit.rtc  # noqa: F401
        return True
    except Exception:
        return False


def version() -> str:
    from importlib.metadata import version as v
    return f"livekit {v('livekit')}"


def run_aec3(lpb, mic, fs: int = 16000) -> np.ndarray:
    import livekit.rtc as rtc
    apm = rtc.AudioProcessingModule(echo_cancellation=True)
    n10 = fs // 100                               # the module takes 10 ms frames
    nfr = min(len(lpb), len(mic)) // n10
    to16 = lambda v: np.clip(np.round(np.asarray(v) * 32768), -32768, 32767).astype(np.int16)
    far, near = to16(lpb[: nfr * n10]), to16(mic[: nfr * n10])
    out = np.zeros(nfr * n10, np.int16)
    for i in range(nfr):
        s = slice(i * n10, (i + 1) * n10)
        apm.process_reverse_stream(rtc.AudioFrame(far[s].tobytes(), fs, 1, n10))
        frame = rtc.AudioFrame(near[s].tobytes(), fs, 1, n10)
        apm.process_stream(frame)
        out[s] = np.frombuffer(bytes(frame._data), np.int16)
    e = out.astype(np.float64) / 32768
    return np.concatenate([e, np.zeros(len(mic) - len(e))])
