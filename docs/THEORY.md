# Theory: how long a logical measurement must stay open

`breakwater_qec.theory` implements the information limits behind hold the merge: PACER V14 Secs. IV-V and
the PACER Recovery Theory. Every function is a statement about a stated model. The tests check each one
against brute force or the numbers in the manuscripts, but the proofs have not had outside review.

## The model

A merge opens m new report tracks (m = d + 1 for the ZZ seam of PACER's CNOT). The detectors see only
differences between consecutive reports, so each track's orientation is known only up to complement, and
the logical bit depends on the parity of the orientations. If report flips on a track have probabilities
q_t, Theorem 1 gives that track's optimal error, and V14 Eq. (5) gives the parity's:

```python
from breakwater_qec.theory import RecoveryProfile, required_hold
from breakwater_qec.theory.tracks import risk_at

t6 = RecoveryProfile.v14_t6()          # V14's report channel q(t) = 0.16 exp(-(t + 2)/30)
risk_at(t6, m=10, n=9)                 # 0.0301: the split floor at d = 9 (V14 Sec. IV.B)
print(required_hold(t6, m=10, eps=1e-3).report())   # 16 reports; bracket [13, 19]
```

`required_hold` returns the exact value, a bracket from Theorem 1's finite bounds (valid for any profile
and initial bias), Theorem 2's law at finite eps where its assumptions hold, and the bare
n* = (6 tau^2 log m)^(1/3) for reference. Use the exact value or the bracket. The bare n* ignores eps and
gives 45-81% of the exact hold. Under T6 the required hold is 16-17 reports for 1e-3 and 26-27 for 1e-6
from d = 9 to 17. The first report already carries bias 0.70, so the tau-exponents of a saturated start
do not apply.

From the command line: `breakwater hold need -d 9 --eps 1e-3 1e-6`.

## Hidden seam faults and exact decoding

`theory.strip.StripModel` adds single data errors that flip two neighbouring seam checks. They leave the
parity unchanged and cannot be seen locally while reports are near random. The model decodes exactly over
all 2^m orientation states, with an optional seam-fault rate that changes over time:

- the seam-blind decoder (Theorem 1's product) fails under these faults, while the exact decoder mostly
  recovers;
- seam faults never shorten the required hold, for any decoder;
- `seam_dead_time` gives the empirical extra hold from exact-decoder studies at m <= 25: about
  5.2 p^0.65 tau rounds. It is a fit, not a theorem, and it holds the fault rate constant;
- `StripModel.stopping` is the first-crossing rule of Theorem 7. It needs about 0.8 of the best fixed hold
  at target m^-3, with or without seam faults.

The exact enumeration handles m <= 20. Wider seams need the free-fermion form of the same transfer matrix,
which is not yet in Breakwater.

## Floors, summaries, certificates and protection

- `floor.complement_check(circuit, tracks)` verifies on a circuit's own detectors that a set of
  measurements is a track: complementing it changes no detector and flips the target observable. If a set
  fails, the circuit has an absolute reference, and the floor below does not apply.
  `floor.conditional_floor` and `floor.separation` give V14's confidence construction: a capped Hoeffding
  lower limit for every detector-only decoder after a split, against a Clopper-Pearson upper limit for the
  held decoder.
- `summaries` covers V14 Sec. V: n - 1 linear bits preserve temporal distance n but cost a factor of about
  m^((n-1)/2) in risk.
- `certificates` implements Theorem 5's robustness ball. For V14's d = 9 impact the equal radius is
  0.0065 rad.
- `protection` implements Theorem 6: how many seam tracks may stay unprotected, and a linear-programming
  lower bound on the protected count for a menu of schedules, with exhaustive search for small cases.

## Testing the prediction in a circuit

`breakwater hold sweep -d 9 --holds 10,20,30,50` runs V14's equal-duration comparison on the open-model
CNOT. The arms are standard (A), held (B) and split-and-wait (C), and the T6 channel is applied to the new
ZZ seam tracks only. Decoding uses correlated matching on the background model. The output lists failures
next to the theory's floor and required hold. At d = 5 (4,096 shots) the floor for C matches V14 Table II
exactly (11.855%). Held failures fall from 245 at +5 to 40 at +10 and 7 at +20, and background failures stay
at 13 or fewer in every arm. At d = 9 ([results](results/hold_sweep_d9.md)), held failures fall to 27 at +10
(19 reports, against the 16 the theory asks for 1e-3), 1 at +20 and 0 beyond, while split-and-wait stays at
11 to 12.5%. An earlier version of this page reported that longer holds add exposure. That came from a
detector bug in the open-model CNOT, since fixed.
This is an independent implementation of the protocol, not V14's simulator.

## References

- **V14**: J. Kim, PACER manuscript, version 14 (2026). Section, equation, table and supplementary-note
  numbers in this page, the docstrings and `tests/test_theory.py` refer to this version.
- **Recovery Theory**: J. Kim, PACER Recovery Theory (2026). Theorem, corollary and equation numbers refer
  to this note.

Neither document has a public link yet. Until they do, the tests are the check: each one names the result
it reproduces, and the brute-force tests need no outside source.
