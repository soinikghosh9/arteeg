"""Checks three promises of the filter bank on a made-up signal (no patient data).

    python demo.py
"""
import numpy as np

from filterbank import CausalFilterBank

FS, CH, SEC = 256, 2, 20


def run(x, sizes):
    """Feed x in blocks, cycling through `sizes`, as a live stream would arrive."""
    bank, out, ref, i, k = CausalFilterBank(FS, CH), [], [], 0, 0
    while i < x.shape[1]:
        n = sizes[k % len(sizes)]
        b, r = bank.process(x[:, i:i + n])
        out.append(b)
        ref.append(r)
        i, k = i + n, k + 1
    return np.concatenate(out, axis=2), np.concatenate(ref, axis=1), bank


rng = np.random.default_rng(0)
t = np.arange(FS * SEC) / FS
x = 20 * np.sin(2 * np.pi * 10 * t) + rng.normal(0, 5, (CH, t.size))   # 10 Hz rhythm plus noise, in uV

bands, ref, bank = run(x, [x.shape[1]])
d = bank.delay

# 1. Nothing is lost: the bands add back up to the input, only later in time.
assert np.allclose(bands.sum(0)[:, d:], x[:, :-d], atol=1e-9)

# 2. Block size does not matter: a live stream gives the same answer as one long file.
streamed, _, _ = run(x, [1, 7, 64, 33])
assert np.allclose(streamed, bands, atol=1e-9)

# 3. No peeking: changing the future never changes output that was already sent.
cut, y = FS * 10, x.copy()
y[:, cut:] = 1e3 * rng.normal(size=y[:, cut:].shape)
assert np.allclose(run(y, [x.shape[1]])[0][:, :, :cut], bands[:, :, :cut], atol=1e-9)

power = (bands[:, :, 2 * d:] ** 2).mean(axis=(1, 2))
print(f"delay: {1000 * d / FS:.0f} ms")
for name, p in zip(bank.band_labels, power / power.sum()):
    print(f"{name:>10}  {100 * p:5.1f}% of the power")
print("all three checks passed")
