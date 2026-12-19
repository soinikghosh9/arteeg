# ArtEEG

A real-time tool that cleans EEG: it removes blinks, muscle activity and movement from the signal while trying to leave the brain activity alone. It is meant to work on anything from a full cap to a single dry electrode.

**The problem.** Most cleaning methods need many electrodes, a whole recording to look at, or both. A wearable gives you neither. And in patients, a cleaner that is too eager can also remove the spikes and seizures a doctor is looking for. So the question is: how much noise can you remove live, on few channels, without damaging what matters?

```mermaid
flowchart LR
  A[Live EEG, any number of channels] --> B[Is this stretch usable?]
  B -- no --> F[Flag it, leave it unchanged]
  B -- yes --> C[Split into frequency bands]
  C --> D[Look for artifacts in each band]
  D -- none --> O[Pass through unchanged]
  D -- found --> E[Correct only that part]
  E --> O
```

## What I built

- **A streaming engine** that only uses past samples. Output comes out with a short, fixed delay.
- **Any montage:** full cap, reduced cap, headband, bipolar pairs or one channel, with no retraining.
- **An honest status for every sample:** unchanged, corrected, uncertain or unusable. If there is nothing to fix, the signal passes through exactly as it came in.
- **Tests that the engine must pass:** no use of future samples, same result for any block size, and reported delay equal to measured delay.
- **A benchmark** with simulated artifacts, real motion recordings and a separate test of whether spikes and seizures survive the cleaning. It runs simple methods as well as well-known ones.

**Status:** research in progress, not a medical device. The benchmarks are still running and the final test data has not been opened, so I'm not quoting results or claiming it beats simpler methods yet.

## Code here

| File | What it shows |
|---|---|
| `filterbank.py` | The engine's first step. Splits a live signal into frequency bands that add back up to the original. |
| `demo.py` | Checks it on a made-up signal: nothing is lost, block size doesn't matter, and it never looks ahead. |

```
pip install -r requirements.txt
python demo.py
```

## About this repository

The correction method and benchmark code are private while the work is in progress. No patient data is included. I can walk through the full project in an interview: [Soinik Ghosh](https://soinikghosh9.github.io/personal-website/).

Copyright Soinik Ghosh. All rights reserved. Shared for reading and evaluation.
