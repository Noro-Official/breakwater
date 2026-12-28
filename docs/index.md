---
title: Cosmic-ray burst errors for Stim and PyMatching
description: Add particle-impact bursts to Stim circuits, find them in recorded detection events, and test how your decoder copes.
---

# Breakwater

Cosmic rays and other particles that hit a superconducting chip cause bursts of errors across many qubits at once. Most
quantum error correction tools assume errors are independent, so they miss this. Breakwater adds the bursts to your
[Stim](https://github.com/quantumlib/Stim) circuits, finds them in recorded data, and decodes around them.

[Quickstart](QUICKSTART.md){ .md-button .md-button--primary }
[Try it in Colab](https://colab.research.google.com/github/Noro-Official/breakwater/blob/main/examples/colab_use_with_stim.ipynb){ .md-button }

```bash
pip install "breakwater-qec[open]"
breakwater evaluate my_circuit.stim      # would burst-aware decoding help this circuit?
```

## Pick a task

| To | Use |
|---|---|
| add a burst to a circuit | `bw.add_bursts(circuit, preset="willow", ...)` ([bursts](BURSTS.md)) |
| see how your decoder copes with bursts | the [leaderboard](https://github.com/Noro-Official/breakwater/tree/main/leaderboard), or [sinter](STIM.md) |
| decode when you do not know a burst hit | `bw.BurstAwareDecoder(circuit)` ([decoders](DECODERS.md)) |
| find bursts in recorded detection events | `breakwater fit-bursts` ([bursts](BURSTS.md)) |
| test it on your own recorded shots | `breakwater trial` ([trial](TRIAL.md)) |

## What it has shown

In simulation, `BurstAwareDecoder` fails 1.3 to 3.1 times less often than correlated PyMatching on strong bursts at d = 5 to 9,
if the errors land at the start of each round. Spread evenly through the round, the gain is 8% at d = 5 and 16% at d = 7. No decoding gain has
been shown on hardware data. [What the evidence shows](EVIDENCE.md).

## Cite

Use the repository's `CITATION.cff` (GitHub's "Cite this repository" button) and the PACER paper,
[arXiv:2611.14583](https://arxiv.org/abs/2611.14583).
