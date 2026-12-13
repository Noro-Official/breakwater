# Campaign C — PAEMS analysis kit

`paems_local_masks.py` is a local-first runner for a Stim circuit and an acquisition-ordered b8 detection-event stream. It runs Breakwater's burst finder, exports candidate event windows, and creates four training conditions: original, burst-window exclusion, equal-duration random exclusions, and a conventional high-activity exclusion. It also creates a chronological holdout split and records event diagnostics. Raw data are read in place and are not copied into the output folder.

Example:

```powershell
python paems_local_masks.py --breakwater-src <probe-track>/src --circuit local_paems.stim --events-b8 local_events.b8 --out local_masks
```

This runner produces masks, not PAEMS-specific fitted qubit/coupler parameters. A lab adapter must map the local event schema to the circuit and its calibration fitter. Before interpreting temporal bursts, the lab must confirm that the stored order is acquisition order and that shots have not been independently shuffled.

## Public-stream dry run

I ran the adapter on one public Willow 105-qubit sample (`d7_at_q6_7`, X basis, 250 rounds, 50,000 shots) to exercise the data path. The detector b8 file had 12,000 detectors per shot. Breakwater's local neighborhood/persistence finder returned no windows at z = 8; the conventional global high-activity control excluded 73,964 of the 10,000,000 training rounds at a per-round threshold of 11 detector events. The saved [manifest](willow_public_example/mask_manifest.json) and [window table](willow_public_example/windows.csv) contain no raw syndrome bits. The Willow archive README does not guarantee shot acquisition ordering, so this is a pipeline dry run, not a Willow radiation measurement. A separate count-per-shot screen finds two candidate windows in the same run under a different statistic and threshold; neither scan independently classifies an impact.

The local and Drive searches did not locate PAEMS records or a schema, so no PAEMS result or fitted qubit/coupler comparison is claimed. The campaign can proceed when a dataset export, its acquisition-order metadata, and the associated fitting workflow are available.
