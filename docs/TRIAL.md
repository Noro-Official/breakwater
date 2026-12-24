# Try it on your data

`breakwater trial` answers one question about a memory experiment you have already run: **does burst-aware
decoding make fewer logical errors on your recorded shots?** It takes one command, runs on your machine, and
writes a report with counts and settings but no detection events or logical outcomes.

We do not yet have a result from hardware data. If you run it, a "no difference" or "it hurt" is as useful to us
as a success.

## See a report first

```bash
pip install "breakwater-qec[open]"
breakwater trial --synthetic --out demo
```

This uses made-up data, and the report says so.

## What you need

| file | format | notes |
|---|---|---|
| the circuit you ran | `.stim` | with `QUBIT_COORDS` and detector coordinates, and noise close to your device's |
| detection events | `.b8`, `.01` or `.dets` | in the order the shots were taken |
| actual logical flips | `.b8` or `.01` | one record per shot, measured, not predicted |
| your calibrated error model | `.dem`, optional | replaces the circuit's noise for every decoder |

These are the files in Google's public surface-code and repetition-code releases, among others. Convert your
own with `stim convert` or `stim.write_shot_data_file`.

## Run it

If you know what kind of burst to expect, name it:

```bash
breakwater trial --circuit run.stim --events events.b8 --observables flips.01 \
    --preset willow_repetition_2024_fit --p-depol 0.05 --cycle-time-us 1.1 --out trial
```

Leave out `--preset` and it searches a range of bursts at once. `--fit` fits the burst to the first half of your
shots instead, which works only if bursts there are strong and long enough to find. `breakwater presets` lists the published ones.

## What it does

1. The first half of the shots, in time order, fixes the settings: the burst model, if fitted, and how much
   evidence a shot needs before a burst model is used. That second setting is matched to how noisy your device
   actually is.
2. The second half is scored once by plain PyMatching, correlated PyMatching and Breakwater. **Correlated
   PyMatching is the baseline to beat**, because it is free and knows nothing about bursts.
3. The verdict is a paired test (exact McNemar) on the shots where only one of those last two failed: "helped",
   "hurt" or "no resolved difference", at the 5% level.

## Read the result with care

- **Bursts are rare.** Google saw about one every ten seconds on its 2022 device and well under one a minute on
  Willow in 2024, so a short run may hold none. The report says how many scored shots used a burst model. About 1 in 10,000 are false alarms, so if there are no
  more than that you have probably seen no bursts.
- **It takes many disagreements.** In our simulations Breakwater fixes about 1.5 to 2 shots for each one it breaks.
  Resolving that takes roughly 100 shots on which the two decoders disagree. With fewer, expect "no resolved
  difference" even if there is a real gain.
- **Decide before you look.** Choose the preset and strength, run once, and report that run. Trying several and
  keeping the best makes the p-value meaningless.
- **A shot must contain the burst.** Decoding is per shot, so bursts much longer than a shot look like a noisier
  device across many shots. They help less here than `breakwater fit-bursts` would suggest.
- The test covers this device, circuit and burst model, not burst-aware decoding in general.

## Share it

Open a "Trial result" issue and paste `trial.md`, whatever the verdict. If your data are public, link them, so
that others can repeat the test. For help preparing files, use the "Try it on my setup" issue instead.
