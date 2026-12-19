"""Exact-reconstruction causal filter bank.

With causal low-pass filters LP_1..LP_{K-1} at increasing cutoffs, the bands

    b_0 = LP_1 x,   b_k = LP_{k+1} x - LP_k x,   b_{K-1} = x - LP_{K-1} x

sum to x for any choice of filters (the sum telescopes), so the bank adds no
reconstruction error and, in the IIR form, no delay. In the FIR form every low-pass
is a linear-phase FIR of the same length, x is replaced by x delayed by D=(N-1)/2,
and the bands sum to x delayed by D.

The bank is stateful: process() may be called with blocks of any length and the
result is identical to filtering the concatenated signal in one call.

Selectivity (measured on the project's tone tests): differences of IIR low-passes
leak badly because their phase responses differ (a 10 Hz tone puts 35% of its power
in 8-13 Hz and 49% in 13-30 Hz with 4th-order Butterworth). The linear-phase FIR form
with a 250 ms delay keeps >= 98% of the power of 2, 6, 10, 20 and 45 Hz tones in the
right band. FIR is therefore the default; the delay is the latency budget. The IIR
form is kept for zero-delay research use and must not be used for band-specific
detection.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

DEFAULT_EDGES_HZ = (4.0, 8.0, 13.0, 30.0, 70.0)


def usable_edges(fs: float, edges=DEFAULT_EDGES_HZ, max_frac: float = 0.4) -> tuple[float, ...]:
    """Drop edges at or above max_frac * fs so every low-pass is realisable."""
    out = tuple(e for e in sorted(edges) if 0 < e < max_frac * fs)
    if not out:
        raise ValueError("no usable band edges for this sample rate")
    return out


class CausalFilterBank:
    def __init__(self, fs: float, n_channels: int, edges=DEFAULT_EDGES_HZ,
                 kind: str = "fir", order: int = 4, fir_taps: int | None = None,
                 delay_ms: float | None = 250.0):
        self.fs = float(fs)
        self.n_channels = int(n_channels)
        self.edges = usable_edges(fs, edges)
        self.kind = kind
        self.n_bands = len(self.edges) + 1
        if kind == "iir":
            self._sos = [signal.butter(order, e, btype="low", fs=fs, output="sos") for e in self.edges]
            self._zi = [np.zeros((s.shape[0], n_channels, 2)) for s in self._sos]
            self.delay = 0
        elif kind == "fir":
            # Length from the latency budget (delay = (n-1)/2), else from the lowest edge.
            if fir_taps:
                n = int(fir_taps)
            elif delay_ms is not None:
                n = 2 * int(round(delay_ms * fs / 1000.0)) + 1
            else:
                n = int(2 * round(1.5 * fs / self.edges[0]) + 1)
            n += (n + 1) % 2  # odd length -> integer delay
            self._fir = [signal.firwin(n, e, fs=fs) for e in self.edges]
            self._fzi = [np.zeros((n_channels, n - 1)) for _ in self._fir]
            self.delay = (n - 1) // 2
            self._dline = np.zeros((n_channels, self.delay))
        else:
            raise ValueError("kind must be 'iir' or 'fir'")

    @property
    def band_labels(self) -> list[str]:
        e = (0.0,) + self.edges + (self.fs / 2,)
        return [f"{e[i]:g}-{e[i + 1]:g} Hz" for i in range(len(e) - 1)]

    def reset(self) -> None:
        if self.kind == "iir":
            for z in self._zi:
                z[...] = 0.0
        else:
            for z in self._fzi:
                z[...] = 0.0
            self._dline[...] = 0.0

    def _delayed(self, x: np.ndarray) -> np.ndarray:
        if self.delay == 0:
            return x
        cat = np.concatenate([self._dline, x], axis=1)
        self._dline = cat[:, -self.delay:].copy()
        return cat[:, : x.shape[1]]

    def process(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x (C, n) -> (bands (K, C, n), reference (C, n)).

        `reference` is the signal the bands sum to: x itself (IIR) or x delayed by
        `self.delay` samples (FIR). Corrections must be subtracted from it.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != self.n_channels:
            raise ValueError(f"expected ({self.n_channels}, n) block, got {x.shape}")
        lows = []
        if self.kind == "iir":
            for k, sos in enumerate(self._sos):
                y, self._zi[k] = signal.sosfilt(sos, x, axis=1, zi=self._zi[k])
                lows.append(y)
        else:
            for k, b in enumerate(self._fir):
                y, self._fzi[k] = signal.lfilter(b, [1.0], x, axis=1, zi=self._fzi[k])
                lows.append(y)
        ref = self._delayed(x)
        bands = np.empty((self.n_bands,) + x.shape)
        bands[0] = lows[0]
        for k in range(1, len(lows)):
            bands[k] = lows[k] - lows[k - 1]
        bands[-1] = ref - lows[-1]
        return bands, ref
