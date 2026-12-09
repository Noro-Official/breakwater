# Reliability and power

Two calculators turn burst physics into decisions. `reliability` answers what a burst rate and a layout's
per-burst failure probability mean for a real computation. `power` answers how much data an experiment
or a simulation needs before it can answer its question. Both run without Stim.

## Reliability

A computation lasts T seconds at cycle time t. Bursts arrive as a Poisson process at rate λ, each one
fails the computation with probability q, and the background logical error rate is ε per round. Then

    P(success) = (1 - ε)^(T/t) · exp(-λ T q (1 - flagged))

where `flagged` is the share of burst failures a detector catches and turns into a retry. Each input is
an exact number or a measurement: `k/T` for a rate (k bursts in T seconds), `f/n` for a probability.
Measurements carry their uncertainty (Jeffreys posteriors) to every output.

    breakwater reliability --cycle-time-us 1.1 --duration 10min --rate 6/600 \
        --design shallow=45/100 --design typed=20/100 --background 1e-10 --target 0.9

The table gives P(success), the expected burst, silent and background failures, the bursts' share of
silent failures, the mean time to silent failure, the longest run that meets the target, and the
largest burst rate the run tolerates. The numbers in this example are illustrative. For a layout, take q
from a burst simulation (`stim_burst.failure_rates`, F minus quiet, per burst) or from a measurement.

The model assumes independent bursts, a q that does not depend on what the computation is doing when a
burst lands, and background errors independent between rounds. It reproduces a direct Poisson
simulation (tests/test_reliability.py).

## Power

| question | command | method |
|---|---|---|
| shots per arm to resolve a ratio of failure rates | `breakwater power ratio --p-a 0.02 --p-b 0.009` | Wald test on the log ratio of independent arms; checked by simulation |
| bursts and exposure for a rate to ±25% | `breakwater power rate --rate 3e-10 --rel-width 0.25` | exact Garwood interval |
| bursts for a holdout test to catch a wrong decay time | `breakwater power holdout --tau-ratio 1.5` | simulation of `burst_holdout` with synthetic events |

Two results bear on current work:

- M3's ratio of 2.22 at failure rates near 2% and 0.9% needs about 2,000 shots per arm for 80% power with
  independent arms. Paired decoding on the same shots needs fewer, so this is an upper bound.
- A burst rate to ±25% needs 66 bursts. Google's archive holds about six, so its rate is known to roughly
  a factor of two, and a holdout split of it cannot test the decay time (see BURSTS.md).
- Catching a decay time that is wrong by 1.5x with 80% power takes about 16 bursts, 8 per half (power
  0.65 at 6 per half, 0 at 4).

The holdout power depends on how much single events scatter, which `power.synthetic_events` sets (15%
in decay time by default). Treat it as a planning number, not a guarantee.
