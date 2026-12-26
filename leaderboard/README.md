# Burst-decoding leaderboard

Which decoder makes the fewest mistakes when some shots contain a burst and nothing says which ones?

<!-- table -->
| | decoder | score | `surface_d5` | `surface_d7` | `surface_d7_long` |
|---:|---|---:|---:|---:|---:|
| 1 | [Breakwater](https://github.com/Noro-Official/breakwater), run by the maintainer | 0.63 | 1.58%\* (1.46% to 1.71%) | 1.03%\* (0.94% to 1.14%) | 0.42%\* (0.36% to 0.49%) |
| 2 | [PyMatching, correlated](https://github.com/oscarhiggott/PyMatching), run by the maintainer | 1.00 | 2.11% (1.98% to 2.26%) | 1.74% (1.61% to 1.87%) | 0.76% (0.67% to 0.84%) |
| 3 | [PyMatching](https://github.com/oscarhiggott/PyMatching), run by the maintainer | 1.35 | 2.64%\* (2.49% to 2.80%) | 2.03%\* (1.90% to 2.17%) | 1.23%\* (1.13% to 1.34%) |
|  | Correlated matching told each burst (reference, not an entry) | 0.57 | 1.38%\* (1.27% to 1.50%) | 0.89%\* (0.80% to 0.98%) | 0.40%\* (0.35% to 0.47%) |
<!-- /table -->

Failures per shot, with 95% intervals. The score is the number of failures relative to correlated PyMatching, averaged
over the three tasks: lower is better, and 1 means no better than PyMatching. A star marks a difference from PyMatching
with p below 0.01 (exact McNemar test on the same shots).

All of this is simulation. A good score here does not show that a decoder helps on a device.

## Enter

1. Write a file that defines `make_decoder(circuit)`. It returns an object whose `decode_batch(events)` takes a boolean
   array (shots, detectors) and returns the predicted flip of the logical observable for each shot.
2. Try it on 10,000 shots per task whose answers are public:

   ```bash
   pip install -e ".[open]"
   python leaderboard/leaderboard.py dev my_decoder.py
   ```

3. Write your predictions for the test shots, fill in `entry.json`, and open a pull request with the new folder:

   ```bash
   python leaderboard/leaderboard.py predict my_decoder.py --name my-decoder
   ```

You send predictions, not code, so closed and proprietary decoders can enter. Any language works: the predictions are
one bit per shot, in order, least significant bit first. Please link to a paper or a repository if there is one.

[`entries/breakwater/decoder.py`](entries/breakwater/decoder.py) is a complete example.

## The tasks

Each has 40,000 test shots of a rotated surface-code memory with 3d rounds and 0.1% background noise. Half of the shots
contain one burst, at a random place and time. The circuit in each folder describes the background noise only.

| task | distance | bursts |
|---|---:|---|
| `surface_d5` | 5 | small, gone within the shot |
| `surface_d7` | 7 | small and up to stronger, gone within the shot |
| `surface_d7_long` | 7 | wide and weak, often outlasting the shot |

[`make.py`](make.py) has the exact ranges. On a real device nearly every shot is free of bursts, so these tasks reward
sensitivity more than practice would. `results.json` gives failures with and without a burst separately.

## Rules

- Decode each shot on its own. Do not combine information across shots.
- Tune on the public shots only. Do not use repeated scoring to tune.
- Do not try to recover the sealed answers or the seed.

## How the answers are sealed

The maintainer holds the test answers. Their SHA-256 has been in [`tasks/index.json`](tasks/index.json) since the tasks
were published, so they cannot be changed afterwards without anyone noticing. The answers will be published when this
version is retired. The maintainer also wrote Breakwater, so its entry was made by someone with access to the answers: treat it as a
baseline, not as a contestant.

Maintainers score with `python leaderboard/leaderboard.py score --answers FILE`, which rewrites the table above.
