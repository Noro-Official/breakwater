# What the evidence does and does not show

Breakwater reports its limits next to its results. This page collects them.

- **Decoding with no settings.** The gain is for strong bursts on surface codes: 1.3, 1.9 and 3.1 times fewer failures
  at d = 5, 7 and 9, if the burst's errors land at the start of each round. Spread evenly through the round, strong random bursts
  give 8% fewer failures than PyMatching at d = 5 and 16% fewer at d = 7. How a real burst divides its errors within a round has not
  been measured here. For short bursts of strength 0.05 or less nothing was resolved, and color and qLDPC codes gain little or
  nothing so far. See [DECODERS.md](DECODERS.md).
- **Hold the merge.** On 64 dose-matched impacts per distance (pre-registered, p = 1e-3), burst-hit CNOT
  failures under the standard schedule showed no resolved decrease from d = 9 to 15; with a 50-round hold
  they fell 6.3-fold [5.1, 8.2] per distance step, 230 times below the standard schedule at d = 15 (that Λ is
  a post-hoc summary; the frozen trend test returned GROWS). The benefit needs strong, fast-decaying
  relaxation bursts and weak burst dephasing, is fragile at d = 9, and a detection-count trigger kept only
  about a quarter of it there. One simulated device model; see [HOLD.md](HOLD.md).
- **Deciding when to hold.** At 1% false delays, `hold.Controller` kept about 70% of the fixed hold's benefit at d = 9,
  against 20 to 39% for the count trigger. A real machine needs about 1 false delay in 30,000 gates; the lowest rate
  tested is 1 in 1,000. See [the results](results/hold_policy.md).
- **Layout exposure (HAL-RISE).** Among routed HAL layouts of one [[24,4,4]] code within 2% of the cheapest
  hardware cost, choosing the least-exposed one cut static uncorrectable area from 45.96 to 0.74 mm². Static
  area is a geometric screen, not a logical error rate. In the first paired circuit-level check (one layout
  pair), the refined layout showed **no benefit with an ordinary decoder**: no resolved difference under
  Gaussian bursts, and a higher failure rate under hard-disk bursts. It was better (by 2.5 percentage points)
  only when the decoder was told about the burst. See [HAL-RISE](projects/HAL_RISE.md).
- **Hardware data (Google Willow 2024).** Breakwater searched all 2×10¹⁰ rounds of Google's public
  distance-29 repetition-code archive. It was not told where or when the bursts were, but its 50-round window was chosen
  on injected bursts of the published size and decay ([how](BURSTS.md#search-window-and-long-bursts)). It found 10 bursts (published: 6; rate interval 2.4 to 9.2 per
  10¹⁰), decaying in 517 µs (published range 400 to 700 µs) over about 35 qubits (published: roughly 30), and a
  holdout across experiments was consistent. Every event ships with the package. See
  [WILLOW_2024.md](WILLOW_2024.md).
- **Placement (PACER).** In PACER's lattice-surgery CNOT simulations at d = 9, the typed protection layout had
  lower logical risk than deep (1.62x) and shallow (3.58x) layouts under a deployable correlated decoder,
  and was lower wherever the [robustness map](results/robustness_map.md) resolves that comparison. One archived result (the five-round reversal) did not replicate.
  Details: [research status](RESEARCH.md).
- **Simulation only.** Every recommendation is a simulation result under stated burst models. None has been
  validated on hardware.
