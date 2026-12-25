# If you run a device

Your data stays with you. Every command below runs on your machine, and the reports hold counts and settings only.

**Would burst-aware decoding have made fewer errors on your shots?** You need the circuit, the detection events and the
actual logical outcomes.

```bash
breakwater trial --synthetic                     # see a report on made-up data first
breakwater trial --circuit run.stim --events events.b8 --observables flips.01 --out trial
```

**Are there bursts in your data, and what are they like?** You get their place, footprint, decay time and strength.
This is how Breakwater [found Google's published bursts](../WILLOW_2024.md) in the raw archive. See
[Bursts in Stim circuits](../BURSTS.md).

**No error correction yet?** Bit-flip or charge-parity traces are enough for a catalogue of bursts, with or without a
muon detector. See [Bursts in monitoring data](../MONITORING.md).

**Would waiting out a burst help your chip?**

```bash
breakwater hold assess --events run.b8 --circuit memory.stim
```

We want the result whatever it says. [How to run a trial and share it](../TRIAL.md) ·
[open an issue about your setup](https://github.com/Noro-Official/breakwater/issues/new?template=try-on-my-setup.yml)
