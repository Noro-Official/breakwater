# A real burst: Google's 2022 repetition-code shots

**Status: draft. Nothing has been run on the real shots.** The rules are in [`protocol.json`](protocol.json), and
`chain.py run` refuses to start until they are registered.

Google ran a distance-25 repetition code for 500,000 shots and
[put its error floor down to one high-energy event](https://arxiv.org/abs/2207.06431). The shots are public (Zenodo
6804040) and [in the order they were taken](https://arxiv.org/abs/2612.09243). The question is whether burst-aware
decoding makes fewer errors on them than correlated PyMatching.

## How likely is it to find an answer?

Not very, unless the burst was small and disturbed the readout. Each row is 24 simulated bursts, on a device noisier and
less even than the decoders' model of it. The first three numbers are failures per burst on the distance-9 chains. The
last three are how often the test reports fewer failures for Breakwater (p < 0.05).

| burst | PyMatching | Breakwater | told the burst | gain found, d = 9 | gain found, d = 13 | gain found, d = 25 |
|---|---:|---:|---:|---:|---:|---:|
| none | 62 | 62 | 62 | 0% | 0% | 0% |
| local, with readout errors | 479 | 436 | 420 | 54% | 79% | 38% |
| medium, with readout errors | 379 | 356 | 350 | 25% | 8% | 12% |
| medium, relaxation only | 488 | 489 | 481 | 4% | 4% | 8% |
| chip-wide, with readout errors | 425 | 407 | 407 | 17% | 4% | 0% |

- **"No resolved difference" is the likeliest result**, and would not show that burst-aware decoding fails.
- **Wide bursts leave little to gain.** They raise every error rate by about the same factor, and matching depends mostly on
  how the rates compare with each other. Even a decoder told the exact burst is hardly better there.
- It never reported more failures on the distance-9 chains, and with no burst it reported nothing.
- With 24 bursts a row, these percentages are rough: 54% could be anywhere from about 35% to 72%.
- The real burst's size, duration and effect are not known. These four cases are guesses that give a few dozen failures
  at distance 25, as the published figures imply.

## Why distance-9 chains

At distance 25 the burst causes only a few dozen failures. Chains of nine data qubits cut from the same shots fail about
twenty times more often, which leaves more to compare. The cut is exact: a data qubit's flip is the recorded
observable's flip plus the parity of the detection events between them (`tests/test_google_2022_chain.py`).

Distance 9 was made the primary comparison before this table was computed, on the strength of a smaller trial. In the table
distance 13 does better for one kind of burst and worse for two. It stays secondary.

## Running it

```bash
python benchmarks/google_2022_chain/chain.py simulate --out runs/chain_sim   # the table above, about an hour on 2 cores
python benchmarks/google_2022_chain/chain.py check ROOT                      # circuits and file sizes only, no shots
python benchmarks/google_2022_chain/chain.py run ROOT --out runs/chain       # after registration
```

Run `check` before registering. The folder names in the archive have not been seen yet, so the pattern in the protocol
is a guess. It needs `StreamDecoder` (#41), which this branch includes.
