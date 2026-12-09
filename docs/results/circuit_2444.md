# HAL-RISE circuit-level memory validation for [[24,4,4]]

Under the prespecified persistent Gaussian disturbance with ordinary decoding, the refined layout had
**26.819%** logical failures per shot. The original layout had
**26.373%**. The difference was
**+0.446 percentage points** (95% paired event-bootstrap interval
[-0.696, +1.605]). This interval spans zero. Under hard-disk bursts, the paired effect
changed sign between ordinary decoding (+2.972 percentage points) and burst-informed decoding
(−2.539 percentage points). Both hard-disk intervals exclude zero. This links the static
erasure benefit to decoder information in the hard-disk control and leaves the primary
ordinary-decoder benefit unconfirmed. A descriptive paired analysis estimated the hard-disk
decoder-by-layout interaction at -5.511 percentage points
(95% pointwise interval [-7.678, -3.394]), using the same event blocks.

The comparison uses the cheapest routed original, circular seed 10, and the best eligible rerouted
refinement, community seed 38. At the 2% cap, the cheapest original was also the best original by
static exposure. [Held-out layout benchmark](heldout_2444.md)

## Circuit and checks

Both layouts use the same indexed CSS checks, the same four independent observables per basis,
and five rounds of ancilla-based check extraction. The shared schedule uses 8 X-check and
8 Z-check CNOT layers per round. The circuit includes background faults at CNOTs,
idle locations, resets, and measurements, each at probability 0.001. Both layouts share the
sampled background faults and the event draw. The physical coordinates determine which data
and active check sites the burst affects.

A failure is any of the four tracked logical bits flipping after BP plus OSD-0 decoding.
The informed decoder receives the event position, onset, extraction block, and disturbance model
to update its priors. Each decoder has to infer the realized fault from the detector record.
The ideal circuits produced zero detector and logical flips. Direct multi-fault injection agreed
with XOR of the individual fault signatures in both bases. Across 1,024 hard-disk event,
layout, and basis combinations, the no-background circuit's ambiguity criterion agreed exactly
with the algebraic CSS erasure criterion. Ambiguous footprints changed from
17 to 0 in X memory and 17 to 0
in Z memory, out of 256 tested impact locations in each basis.
The ordinary decoder's common background-only controls
had 1329 X-memory failures and 1354 Z-memory failures out of 8,192 shots per basis. This is a
pooled quiet failure rate of 16.38%. A post-run audit of the background detector error models
found zero individual detector-silent logical mechanisms in either basis. In X memory, 20
detector signatures each corresponded to more than one logical mask among the individual
mechanisms. Z memory had no such signatures. The rates include the substantial quiet failure
floor of this extraction schedule and decoder.

## Paired logical failure rates

Each noise model uses 256 matched events and 32 shots
per event per basis. Pooled rows contain 16,384 paired shots per model and decoder, with equal
basis weights. Intervals resample entire events, keeping both layouts and both bases together.
Differences are refined minus original. Intervals are pointwise. The computation used 32 shots
per basis per event after a pre-outcome runtime revision from 128. The event bank and analysis
were fixed across that revision, and the aborted run contributed no outcomes.

| Disturbance | Decoder | Basis | Original | Refined | Difference (pp) | 95% paired interval (pp) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Hard disk | Ordinary | pooled | 37.915% | 40.887% | +2.972 | [+0.928, +5.048] |
| Hard disk | Ordinary | X | 37.891% | 41.064% | +3.174 | [+1.050, +5.322] |
| Hard disk | Ordinary | Z | 37.939% | 40.710% | +2.771 | [+0.549, +4.968] |
| Hard disk | Burst-informed | pooled | 23.199% | 20.660% | -2.539 | [-4.120, -1.056] |
| Hard disk | Burst-informed | X | 23.059% | 20.447% | -2.612 | [-4.321, -0.989] |
| Hard disk | Burst-informed | Z | 23.340% | 20.874% | -2.466 | [-4.114, -0.903] |
| Persistent Gaussian | Ordinary | pooled | 26.373% | 26.819% | +0.446 | [-0.696, +1.605] |
| Persistent Gaussian | Ordinary | X | 26.196% | 27.295% | +1.099 | [-0.208, +2.466] |
| Persistent Gaussian | Ordinary | Z | 26.550% | 26.343% | -0.208 | [-1.453, +1.074] |
| Persistent Gaussian | Burst-informed | pooled | 20.935% | 20.227% | -0.708 | [-1.477, +0.073] |
| Persistent Gaussian | Burst-informed | X | 21.265% | 20.007% | -1.257 | [-2.197, -0.305] |
| Persistent Gaussian | Burst-informed | Z | 20.605% | 20.447% | -0.159 | [-1.135, +0.830] |
| Persistent phase-biased Gaussian | Ordinary | pooled | 25.476% | 25.543% | +0.067 | [-0.903, +1.068] |
| Persistent phase-biased Gaussian | Ordinary | X | 28.723% | 29.187% | +0.464 | [-0.916, +1.868] |
| Persistent phase-biased Gaussian | Ordinary | Z | 22.229% | 21.899% | -0.330 | [-1.245, +0.623] |
| Persistent phase-biased Gaussian | Burst-informed | pooled | 20.703% | 20.190% | -0.513 | [-1.263, +0.220] |
| Persistent phase-biased Gaussian | Burst-informed | X | 23.071% | 22.058% | -1.013 | [-2.124, +0.073] |
| Persistent phase-biased Gaussian | Burst-informed | Z | 18.335% | 18.323% | -0.012 | [-0.854, +0.818] |

The test uses synthetic disturbance models and one held-out layout pair. Layout differences enter
through burst exposure. The circuit keeps gate ordering, timing and quiet fault probabilities equal,
so the result addresses the effect of geometry within these simulations. Hardware characterization
would be needed to calibrate the burst models and any route-dependent timing or gate noise.

[Paired effect figure](circuit_2444.png) · [Protocol, domain and routed layout inputs](../../research/experiments/hal_rise/circuit_2444) · [Simulator](../../research/experiments/hal_rise/validate_circuit.py) · [Raw per-event paired counts and summaries](circuit_2444_events.json.gz)

## Reproduce

From a Breakwater checkout with Python 3.12:

```sh
python -m pip install -e . numpy==2.2.6 scipy==1.17.0 stim==1.16.0 ldpc==2.2.8 networkx
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python research/experiments/hal_rise/validate_circuit.py \
  research/experiments/hal_rise/circuit_2444 --workers 6 --out circuit_2444_recomputed.json
```

Compressed results SHA-256 `059d45767a2163e1d1d4857e9ea6f45c854d22e1d9b085dcd4b8345a0e19fc06`
