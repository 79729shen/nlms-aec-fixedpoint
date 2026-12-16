"""Streaming echo canceller for real devices (the production candidate).

Everything runs block by block (B = 128 samples = 8 ms at 16 kHz), with fixed
memory and no look-ahead, the way it would run on a product:

    far-end block, microphone block
        -> DelayEstimator   finds the loudspeaker -> microphone latency online
        -> FDKF (+ shadow)  linear echo canceller on the delay-aligned far end
        -> ResidualSuppressor  removes the echo the linear filter leaves
        -> output block (one block = 8 ms later, from the overlap-add)

Why each part is there (all found on real recordings, Microsoft AEC Challenge):

* Delay: device latency ranges from ~10 ms to over 700 ms, far longer than a
  512-tap (32 ms) filter. The delay is found by GCC-PHAT on 4x decimated
  signals, updated every 0.25 s from the last 2 s, and only accepted after two
  agreeing, confident estimates. Until then the microphone passes through.
* Uncertainty floor: some devices capture digital silence for the first
  fraction of a second while the loudspeaker already plays. A plain Kalman
  filter then concludes "no echo, with certainty" (its uncertainty P collapses
  and the process noise (1 - A^2)|W|^2 is zero because W = 0) and never
  adapts again. Here P is kept above a small fraction of a data-driven scale
  2 Psi_D / (Psi_X * partitions), the largest coefficient power the microphone
  level allows, which also makes the filter independent of the device gain.
* Shadow filter: a cheap partitioned-block NLMS runs alongside. If it beats
  the Kalman filter by `copy_margin_db` for `copy_hold` blocks (path change,
  wrong state), its coefficients are copied into the Kalman filter; if the
  Kalman filter is clearly better, the shadow is re-synchronised instead.
* Residual suppressor: real loudspeakers are nonlinear and real rooms ring
  longer than the filter, so the residual echo is much larger than the
  Kalman uncertainty alone predicts. The residual is modelled as
      Psi_R = sum_p P_p |X_p|^2  +  leak_band * |Y|^2   (then a decay tail)
  where leak_band is estimated per band from the covariance of |E|^2 and |Y|^2
  (near-end speech is uncorrelated with Y, so double-talk does not bias it).
  The gain G = max(g_min, 1 - gamma Psi_R / Psi_E) is never allowed to push
  the output below the background noise floor, so the noise stays continuous.

All arrays follow `dtype` (float64 or float32) so the float32 behaviour of a
DSP / application-processor port can be checked on a PC.
"""

from __future__ import annotations

import numpy as np
import scipy.fft as sfft
from scipy.signal import butter, sosfilt


def _cplx(dtype):
    return np.complex64 if np.dtype(dtype) == np.float32 else np.complex128


class DelayEstimator:
    """Online loudspeaker -> microphone delay (GCC-PHAT, decimated by `dec`)."""

    def __init__(self, fs=16000, dec=4, window_s=2.0, every_s=0.25, max_delay_s=1.0,
                 smooth=0.7, min_far_dbfs=-50.0, min_conf=18.0, confirm=2, confirm_change=4,
                 dtype=np.float64):
        self.dtype = np.dtype(dtype)
        self.dec = int(dec)
        self.sos = butter(4, 0.9 / dec, output="sos").astype(self.dtype)
        self.zx = np.zeros((self.sos.shape[0], 2), self.dtype)
        self.zd = np.zeros((self.sos.shape[0], 2), self.dtype)
        self.nw = int(window_s * fs / dec)
        self.max_lag = int(max_delay_s * fs / dec)
        self.nfft = 1 << int(np.ceil(np.log2(self.nw + self.max_lag)))
        self.bx = np.zeros(self.nw, self.dtype)
        self.bd = np.zeros(self.nw, self.dtype)
        self.filled = 0
        self.every = int(every_s * fs / dec)
        self.count = 0
        self.smooth = smooth
        self.min_far = 10 ** (min_far_dbfs / 10)
        self.min_conf = min_conf
        self.confirm = confirm
        self.confirm_change = confirm_change
        self.last_conf = 0.0
        self.S = None
        self.cand, self.ncand = None, 0
        self.delay = None          # in samples at fs
        self.updates = 0

    def push(self, far, mic):
        xf, self.zx = sosfilt(self.sos, far, zi=self.zx)
        df, self.zd = sosfilt(self.sos, mic, zi=self.zd)
        xd = xf[:: self.dec].astype(self.dtype)
        dd = df[:: self.dec].astype(self.dtype)
        n = len(xd)
        self.bx[:-n] = self.bx[n:]
        self.bx[-n:] = xd
        self.bd[:-n] = self.bd[n:]
        self.bd[-n:] = dd
        self.filled = min(self.nw, self.filled + n)
        self.count += n
        if self.count >= self.every and self.filled >= self.nw // 2:
            self.count = 0
            if np.mean(self.bx ** 2) > self.min_far:
                self._update()
        return self.delay

    def _update(self):
        self.updates += 1
        X = sfft.rfft(self.bx, self.nfft)
        D = sfft.rfft(self.bd, self.nfft)
        S = D * np.conj(X)
        self.S = S if self.S is None else self.smooth * self.S + (1 - self.smooth) * S
        mag = np.abs(self.S)
        r = sfft.irfft(self.S / (mag + 1e-12 * (mag.max() + 1e-30)), self.nfft)[: self.max_lag]
        k = int(np.argmax(r))
        conf = float(r[k] / (np.mean(np.abs(r)) + 1e-30))
        self.last_conf = conf
        if conf < self.min_conf:
            return
        if self.cand is not None and abs(k - self.cand) <= 1:
            self.ncand += 1
        else:
            self.cand, self.ncand = k, 1
        need = self.confirm if self.delay is None else self.confirm_change
        if self.ncand >= need:
            self.delay = self.cand * self.dec


class FDKF:
    """Partitioned-block frequency-domain Kalman filter with an uncertainty floor
    and an NLMS shadow filter (see the module docstring)."""

    def __init__(self, L=512, B=128, A=0.99, smooth=0.8, floor=0.01,
                 p_init=1.0, p_floor=0.1, scale_smooth=0.995,
                 shadow=True, shadow_mu=0.5, copy_margin_db=1.0, copy_hold=8,
                 dtype=np.float64):
        if L % B:
            raise ValueError("L must be a multiple of B")
        self.dtype, self.cdtype = np.dtype(dtype), _cplx(dtype)
        self.B, self.K, self.Pn, self.nbin = B, 2 * B, L // B, B + 1
        self.A, self.smooth, self.floor = A, smooth, floor
        self.p_init, self.p_floor, self.scale_smooth = p_init, p_floor, scale_smooth
        self.shadow, self.shadow_mu = shadow, shadow_mu
        self.copy_ratio = 10 ** (-copy_margin_db / 10)
        self.copy_hold = copy_hold
        self.xbuf = np.zeros(self.K, self.dtype)
        self.Xh = np.zeros((self.Pn, self.nbin), self.cdtype)
        self.psi_x = np.zeros(self.nbin, self.dtype)
        self.psi_d = np.zeros(self.nbin, self.dtype)
        self.copies_to_main = 0
        self.copies_to_shadow = 0
        self.reset()

    def reset(self):
        self.W = np.zeros((self.Pn, self.nbin), self.cdtype)
        self.Ws = np.zeros((self.Pn, self.nbin), self.cdtype)
        self.Pk = None                      # set from the data scale on the first active block
        self.psi_e = np.zeros(self.nbin, self.dtype)
        self.pm = self.ps = 0.0
        self.better_s = self.better_m = 0

    def _constrained(self, G):
        g = sfft.irfft(G, self.K, axis=1)
        g[:, self.B:] = 0
        return sfft.rfft(g, axis=1).astype(self.cdtype)

    def scale(self):
        """Per-bin, per-partition coefficient power the microphone level allows."""
        return (2 * self.psi_d / (self.psi_x * self.Pn + 1e-30)).astype(self.dtype)

    def process(self, xb, db):
        B = self.B
        self.xbuf[:B] = self.xbuf[B:]
        self.xbuf[B:] = xb
        self.Xh[1:] = self.Xh[:-1]
        self.Xh[0] = sfft.rfft(self.xbuf)
        Db = sfft.rfft(np.concatenate([np.zeros(B, self.dtype), db]))
        X2 = (self.Xh.real ** 2 + self.Xh.imag ** 2).astype(self.dtype)
        far_active = X2[0].sum() > 1e-10 * self.K
        if far_active:
            a = self.scale_smooth
            self.psi_x = a * self.psi_x + (1 - a) * X2[0]
            self.psi_d = a * self.psi_d + (1 - a) * (Db.real ** 2 + Db.imag ** 2)
        if self.Pk is None and far_active:
            self.Pk = np.repeat((self.p_init * self.scale())[None, :], self.Pn, axis=0)
        P_prior = self.Pk.copy() if self.Pk is not None else np.zeros((self.Pn, self.nbin), self.dtype)

        y = sfft.irfft(np.sum(self.W * self.Xh, axis=0), self.K)[B:].astype(self.dtype)
        e = (db - y).astype(self.dtype)
        if self.shadow:
            ys = sfft.irfft(np.sum(self.Ws * self.Xh, axis=0), self.K)[B:].astype(self.dtype)
            es = (db - ys).astype(self.dtype)
        if self.Pk is None or not far_active:
            return e, y, P_prior

        E = sfft.rfft(np.concatenate([np.zeros(B, self.dtype), e]))
        E2 = (E.real ** 2 + E.imag ** 2).astype(self.dtype)
        xp = np.sum(X2 * self.Pk, axis=0)
        self.psi_e = self.smooth * self.psi_e + (1 - self.smooth) * E2
        psi_s = np.maximum(self.psi_e - 0.5 * xp, self.floor * self.psi_e)
        mu = (self.Pk / (xp + 2 * psi_s + 1e-30)).astype(self.dtype)
        self.W += self._constrained(mu * np.conj(self.Xh) * E)
        self.Pk = self.Pk * (1 - 0.5 * mu * X2)
        self.W *= self.A
        W2 = (self.W.real ** 2 + self.W.imag ** 2).astype(self.dtype)
        self.Pk = self.A * self.A * self.Pk + (1 - self.A * self.A) * W2
        self.Pk = np.maximum(self.Pk, self.p_floor * self.scale()[None, :]).astype(self.dtype)

        if self.shadow:
            Es = sfft.rfft(np.concatenate([np.zeros(B, self.dtype), es]))
            norm = X2.sum(axis=0) + 1e-6 * self.K
            self.Ws += self._constrained((self.shadow_mu / norm) * np.conj(self.Xh) * Es)
            self.pm = 0.9 * self.pm + 0.1 * float(np.dot(e, e))
            self.ps = 0.9 * self.ps + 0.1 * float(np.dot(es, es))
            self.better_s = self.better_s + 1 if self.ps < self.copy_ratio * self.pm else 0
            self.better_m = self.better_m + 1 if self.pm < self.copy_ratio * self.ps else 0
            if self.better_s >= self.copy_hold:
                self.W[:] = self.Ws
                self.Pk = np.maximum(self.Pk, self.p_init * 0.1 * self.scale()[None, :]).astype(self.dtype)
                self.pm = self.ps
                self.better_s = 0
                self.copies_to_main += 1
            elif self.better_m >= 4 * self.copy_hold:
                self.Ws[:] = self.W
                self.ps = self.pm
                self.better_m = 0
                self.copies_to_shadow += 1
        return e, y, P_prior


class TwoPathNLMS:
    """Time-domain NLMS in the two-path arrangement (no double-talk detector).

    The background filter adapts on every sample with step mu. The foreground
    filter produces the output and only changes by copying: when the background
    error has been lower by `copy_margin_db` for `copy_hold` blocks, the
    background is copied into the foreground. Near-end speech makes the
    background diverge, its error rises, and nothing is copied, so the output
    filter is protected without any level threshold (the Geigel detector fails
    on real devices whose microphone level is 10-20 dB above the far end).
    When the foreground has been clearly better for a while (after double-talk)
    the background restarts from the foreground.
    """

    def __init__(self, L=512, B=128, mu=0.5, delta=2.0 ** -6, copy_margin_db=0.5, copy_hold=1,
                 resync_margin_db=6.0, resync_hold=8, smooth=0.5, dtype=np.float64):
        self.dtype = np.dtype(dtype)
        self.L, self.B, self.mu = L, B, mu
        self.delta = delta * L / 512
        self.copy_ratio = 10 ** (-copy_margin_db / 10)
        self.resync_ratio = 10 ** (-resync_margin_db / 10)
        self.copy_hold, self.resync_hold, self.smooth = copy_hold, resync_hold, smooth
        self.tail = np.zeros(L - 1, self.dtype)
        self.copies_to_main = 0
        self.copies_to_shadow = 0
        self.reset()
        self.Pn = 1

    def reset(self):
        self.wb = np.zeros(self.L, self.dtype)
        self.wf = np.zeros(self.L, self.dtype)
        self.pf = self.pb = 0.0
        self.nb = self.nf = 0
        self.Pk = 0                       # "adapting" marker for the canceller

    def process(self, xb, db):
        L, B = self.L, self.B
        buf = np.concatenate([self.tail, np.asarray(xb, self.dtype)])
        self.tail = buf[B:].copy()
        X = np.lib.stride_tricks.sliding_window_view(buf, L)[:, ::-1]      # row i = x(n_i), x(n_i - 1), ...
        yf = (X @ self.wf).astype(self.dtype)
        ef = (db - yf).astype(self.dtype)
        energy = np.cumsum(buf * buf)
        energy = energy[L - 1:] - np.concatenate([[0.0], energy[: B - 1]])
        eb = np.empty(B, self.dtype)
        wb, mu, dl = self.wb, self.mu, self.delta
        for i in range(B):
            xv = X[i]
            ei = db[i] - xv @ wb
            eb[i] = ei
            wb += (mu * ei / (energy[i] + dl)) * xv
        s = self.smooth
        self.pf = s * self.pf + (1 - s) * float(ef @ ef)
        self.pb = s * self.pb + (1 - s) * float(eb @ eb)
        self.nb = self.nb + 1 if self.pb < self.copy_ratio * self.pf else 0
        self.nf = self.nf + 1 if self.pf < self.resync_ratio * self.pb else 0
        if self.nb >= self.copy_hold:
            self.wf[:] = wb
            self.nb = 0
            self.copies_to_main += 1
        elif self.nf >= self.resync_hold:
            wb[:] = self.wf
            self.pb = self.pf
            self.nf = 0
            self.copies_to_shadow += 1
        return ef, yf, np.zeros((1, B + 1), self.dtype)


class ResidualSuppressor:
    """Spectral gain after the linear filter; output delayed by one block."""

    def __init__(self, B=128, Pn=4, gamma=3.0, g_min=0.01, smooth=0.8, leak_rate=0.02,
                 leak_max=1.0, decay_db_per_s=-100.0, noise_keep=1.0, noise_rise_db_per_s=3.0,
                 n_bands=8, fs=16000, dtype=np.float64):
        self.dtype, self.cdtype = np.dtype(dtype), _cplx(dtype)
        self.B, self.K, self.nbin, self.Pn = B, 2 * B, B + 1, Pn
        n = np.arange(self.K)
        self.win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * n / self.K)).astype(self.dtype)
        self.gamma, self.g_min, self.smooth = gamma, g_min, smooth
        self.leak_rate, self.leak_max = leak_rate, leak_max
        self.decay = 10 ** (decay_db_per_s * B / fs / 10)
        self.noise_keep = noise_keep
        self.noise_up = 10 ** (noise_rise_db_per_s * B / fs / 10)
        edges = np.unique(np.round(np.geomspace(2, self.nbin, n_bands + 1)).astype(int))
        edges[0] = 0
        self.band = np.zeros(self.nbin, int)
        for j in range(len(edges) - 1):
            self.band[edges[j]:edges[j + 1]] = j
        nb = self.band.max() + 1
        self.nb = nb
        self.eh = np.zeros(nb, self.dtype)
        self.yh = np.zeros(nb, self.dtype)
        self.pey = np.zeros(nb, self.dtype)
        self.pyy = np.zeros(nb, self.dtype)
        self.leak = np.zeros(nb, self.dtype)
        self.e_buf = np.zeros(self.K, self.dtype)
        self.y_buf = np.zeros(self.K, self.dtype)
        self.x_buf = np.zeros(self.K, self.dtype)
        self.X2h = np.zeros((Pn, self.nbin), self.dtype)
        self.psi_e = np.zeros(self.nbin, self.dtype)
        self.psi_r = np.zeros(self.nbin, self.dtype)
        self.noise = None
        self.ola = np.zeros(self.K, self.dtype)
        self.last_gain = np.ones(self.nbin, self.dtype)

    def process(self, eb, yb, xb, P_prior, active=True):
        B = self.B
        for buf, v in ((self.e_buf, eb), (self.y_buf, yb), (self.x_buf, xb)):
            buf[:B] = buf[B:]
            buf[B:] = v
        E = sfft.rfft(self.e_buf * self.win)
        E2 = (E.real ** 2 + E.imag ** 2).astype(self.dtype)
        Y = sfft.rfft(self.y_buf * self.win)
        Y2 = (Y.real ** 2 + Y.imag ** 2).astype(self.dtype)
        X = sfft.rfft(self.x_buf * self.win)
        self.X2h[1:] = self.X2h[:-1]
        self.X2h[0] = X.real ** 2 + X.imag ** 2
        self.psi_e = self.smooth * self.psi_e + (1 - self.smooth) * E2
        if self.noise is None:
            self.noise = E2.copy() + 1e-12
        self.noise = np.minimum(self.noise * self.noise_up, np.maximum(self.psi_e, 1e-12)).astype(self.dtype)

        if active:
            eb_ = np.bincount(self.band, E2, self.nb).astype(self.dtype)
            yb_ = np.bincount(self.band, Y2, self.nb).astype(self.dtype)
            r = self.leak_rate
            self.eh = (1 - r) * self.eh + r * eb_
            self.yh = (1 - r) * self.yh + r * yb_
            self.pey = (1 - r) * self.pey + r * (eb_ - self.eh) * (yb_ - self.yh)
            self.pyy = (1 - r) * self.pyy + r * (yb_ - self.yh) ** 2
            self.leak = np.clip(self.pey / (self.pyy + 1e-30), 0.0, self.leak_max)
            psi_r = np.sum(P_prior * self.X2h, axis=0) + self.leak[self.band] * Y2
            self.psi_r = np.maximum(psi_r, self.decay * self.psi_r).astype(self.dtype)
            G = np.maximum(self.g_min, 1 - self.gamma * self.psi_r / (self.psi_e + 1e-30))
            if self.noise_keep > 0:
                G = np.maximum(G, np.minimum(1.0, self.noise_keep * np.sqrt(self.noise / (E2 + 1e-30))))
            G = G.astype(self.dtype)
        else:
            self.psi_r *= self.decay
            G = np.ones(self.nbin, self.dtype)
        self.last_gain = G
        frame = sfft.irfft(E * G, self.K).astype(self.dtype) * self.win
        self.ola[:B] = self.ola[B:]
        self.ola[B:] = 0
        self.ola += frame
        return self.ola[:B].copy()


class EchoCanceller:
    """The complete streaming canceller: call process(far_block, mic_block)."""

    def __init__(self, fs=16000, B=128, L=512, margin=64, max_delay_s=1.0,
                 linear="fdkf", linear_kw=None, fdkf_kw=None, res_kw=None, delay_kw=None,
                 use_res=True, dtype=np.float64):
        self.dtype = np.dtype(dtype)
        self.B, self.L, self.margin = B, L, margin
        # the filter covers far-end samples [shift, shift + L); a new delay estimate
        # inside this window needs no re-alignment (the filter just moves its peak)
        self.keep_lo, self.keep_hi = margin // 4, L // 2
        self.delay_est = DelayEstimator(fs=fs, max_delay_s=max_delay_s, dtype=dtype, **(delay_kw or {}))
        if linear == "fdkf":
            self.aec = FDKF(L=L, B=B, dtype=dtype, **(fdkf_kw or linear_kw or {}))
        elif linear == "nlms2":
            self.aec = TwoPathNLMS(L=L, B=B, dtype=dtype, **(linear_kw or {}))
        else:
            raise ValueError("linear must be 'nlms2' or 'fdkf'")
        self.res = ResidualSuppressor(B=B, Pn=self.aec.Pn, fs=fs, dtype=dtype, **(res_kw or {}))
        self.use_res = use_res
        self.hist = np.zeros(int(max_delay_s * fs) + 2 * B, self.dtype)   # far-end history
        self.shift = None
        self.realigns = 0
        self.lock_block = None
        self.nblk = 0
        self.mic_delay = np.zeros(B, self.dtype)

    def process(self, far, mic):
        B = self.B
        far = np.asarray(far, self.dtype)
        mic = np.asarray(mic, self.dtype)
        self.hist[:-B] = self.hist[B:]
        self.hist[-B:] = far
        delay = self.delay_est.push(far, mic)
        if delay is not None:
            want = max(0, delay - self.margin)
            if self.shift is None:
                self.shift, self.lock_block = want, self.nblk
            elif want != self.shift and not self.keep_lo <= delay - self.shift <= self.keep_hi:
                self.shift = want
                self.aec.reset()
                self.realigns += 1
        self.nblk += 1
        if self.shift is None:                        # no delay yet: pass the microphone through
            out = self.mic_delay.copy()
            self.mic_delay[:] = mic
            return out
        end = len(self.hist) - self.shift
        xb = self.hist[end - B:end]
        e, y, P_prior = self.aec.process(xb, mic)
        self.mic_delay[:] = mic
        if not self.use_res:
            out = self.res_delay_line(e)
            return out
        return self.res.process(e, y, xb, P_prior, active=self.aec.Pk is not None)

    def res_delay_line(self, e):
        if not hasattr(self, "_e_prev"):
            self._e_prev = np.zeros(self.B, self.dtype)
        out = self._e_prev.copy()
        self._e_prev[:] = e
        return out


def run(far, mic, B=128, **kw):
    """Process whole signals block by block. Returns (out, canceller); `out` is
    aligned with `mic` (the one-block processing delay is removed)."""
    far = np.asarray(far, dtype=np.float64)
    mic = np.asarray(mic, dtype=np.float64)
    n = len(mic)
    nb = -(-n // B) + 1
    pad = nb * B - n
    far_p = np.concatenate([far[:n], np.zeros(pad + max(0, n - len(far)))])[: nb * B]
    mic_p = np.concatenate([mic, np.zeros(pad)])
    ec = EchoCanceller(B=B, **kw)
    out = np.zeros(nb * B, ec.dtype)
    for b in range(nb):
        s = slice(b * B, (b + 1) * B)
        out[s] = ec.process(far_p[s], mic_p[s])
    return out[B:B + n].astype(np.float64), ec
