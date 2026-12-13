# Joint reliability search

Which fixed design and operating rules need the fewest protected sites for this workload?
Run `python examples/09_joint.py` after installing the checkout. The layout-only API
`bw.optimize` stays unchanged.

## Inputs and outputs

```python
import breakwater_qec as bw
from breakwater_qec.joint import Budget, Outcome, Policy, Scenario

# Illustrative numbers. Each row evaluates the whole policy, including trigger errors.
result = bw.optimize_joint(
    workload="example gate",
    policies=[Policy("base"), Policy("prefix hold", (3,), schedule="hold50",
                                    latency=1, schedule_input="prefix")],
    scenarios=[Scenario("short burst", 0.001)],
    outcomes=[
        Outcome("base", "short burst", 1e-6, .01, "example A"),
        Outcome("prefix hold", "short burst", 2e-6, .002, "example B",
                quiet_overhead=.001, burst_overhead=1.0),
    ],
    constraints=Budget(extra_qubits=0, runtime_overhead=.02, trigger_latency_rounds=2),
    target_failure=5e-6,
    mode="estimate",
)
print(result.report())
result.save("search.json")
```

Supply one policy per complete configuration. Use distinct names for different trained
models or thresholds. Each scenario specifies a probability per operation, not a rate
per second. Keep a common operation, burst definition, reference duration, device and
event bank within each comparison. If changing duration affects exposure to new bursts,
include those in the conditional simulation under a common initial-event definition.

For each policy and scenario the score is (1 − π) × quiet risk + π × burst risk.
Runtime uses the same mixture of fractional overheads. Both worst cases must meet their
limits, even if different scenarios maximize cost and risk. The runtime budget limits
expected overhead within each scenario, not individual gate duration. Protected sites
and additional qubits are distinct. Ties after site count use fewer extra qubits, lower
overhead, lower latency, lower risk, then name. The Pareto frontier includes budget-admissible
policies that miss the target so trade-offs remain visible.

- `best` is the first feasible Score or None. `excluded` explains missing evidence and
  resource/information failures. An empty feasible set does not establish a universal physical lower bound.
- `restrict(names, constraints=...)` repeats the search over a subset. Keep the same
  scenarios and target to quantify what removing a sensor or decoder costs.
- Default `upper` requires both upper risk bounds on each row. Supply exact risks or
  simultaneous one-sided bounds over all alternatives and scenarios. The search cannot
  verify coverage. Pointwise intervals after selection can under-cover. Use independent
  held-out impacts for confirmation and respect clustering by impact. Zero observed
  failures alone do not imply zero risk. Bound uncertain runtime inputs conservatively.
- `estimate` is exploratory. The JSON includes input rows, source labels, constraints,
  scores, exclusions and frontier. Record protocol IDs and data hashes in source.
- Schedule inputs are fixed, prefix (syndrome through the decision deadline), or sensor.
  Decoder inputs are syndrome or sensor (syndrome plus measured flag). Latency is in rounds.
  Charge any extra sensing and decoding time to overhead. These are declarations. The
  search checks metadata, not simulator internals. Never provide an oracle as a sensor.
  Freeze the policy before evaluating scenarios. Simulate false alarms, missed events and
  detection delay inside each policy. Do not combine independent marginal improvement factors.

## What the examples establish

The PACER example uses packaged d=9 P4-MB dose-matched impact counts and P4-QC quiet
counts. It assigns illustrative burst probabilities 0.0001 and 0.02. With target 0.0002
and 140% allowed overhead, always extending 50 rounds passes on estimates (0.00018263)
and standard misses (0.00022205). At 2% overhead neither qualifies. This compares two
unconditional schedules. It does not evaluate a real trigger or infer device prevalence.

The independent synthetic example exhausts 40 policies and two decay scenarios. Three
sites store one repetition bit with perfect parity readout. Conditional X errors are
independent given the burst and action. A burst adds 0.42 flip probability at sites 0 and 1,
scaled by 0.1 on hardened sites. Deferral costs 50% more time, adds 0.001 background
risk per bit to 0.002, and scales excess by 0.15 or 0.55. An optional flag detects 90%
of bursts and fires on 0.5% of quiet operations. The flagged decoder can choose the
adjacent pair over a single error for syndrome 01. Only the simulator knows burst truth.

At 1% burst probability, target 0.0001 and 0.8% overhead, no sensor requires two protected
sites. With a flag and majority decoding, deferral allows one. With flag-aware decoding
one suffices without waiting. These are exact enumerations up to floating-point precision
in a toy bit-flip model. The PACER CNOT needs matched protection × schedule × sensor × decoder
data before drawing the same conclusion.

## Import a PACER protection-by-schedule pilot

The PACER repository's `pacer_substitution_d9.py` writes a versioned analysis
JSON with conditional quiet and burst risks, simultaneous bounds, and a
deployability flag for each decoder. After that analysis is complete, load it
in Breakwater and declare the operational burst probability and reliability
target:

    from breakwater_qec.joint import Budget
    from breakwater_qec.pacer_pilot import optimize_pacer_substitution

    result = optimize_pacer_substitution(
        "analysis.json",
        burst_probability=0.001,
        target_failure=1e-4,
        constraints=Budget(extra_qubits=0, runtime_overhead=1.4,
                           trigger_latency_rounds=0),
        mode="upper",
    )
    print(result.report())

The supplied burst probability applies to separate X- and Z-basis scenarios;
the search scores each policy against its worse basis. Oracle F and FC rows are
excluded. `upper` uses the pilot's simultaneous risk bounds; `estimate` uses
the point estimates. Both results remain exploratory because the pilot uses
64 impacts. Use a separate confirmation bank before treating a selected policy
as a reliability demonstration.
