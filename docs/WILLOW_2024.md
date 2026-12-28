# Google's 2024 bursts, recovered from the raw data

Google's below-threshold paper ([Acharya et al. 2024](https://arxiv.org/abs/2408.13687)) reports that its
distance-29 repetition code was limited by rare correlated bursts: six large ones in 2×10¹⁰ cycles,
spanning roughly 30 qubits and decaying over hundreds of microseconds, of unknown origin. The data are
public ([Zenodo 10.5281/zenodo.13273331](https://doi.org/10.5281/zenodo.13273331), CC-BY-4.0).

Breakwater searched all of it, 200 experiments and 2.002×10¹⁰ rounds, with its general-purpose burst
finder. It was not told where or when the bursts were. The search was not fully blind: its 50-round window was chosen on
X/sample_00 with injected bursts of the published footprint and decay ([trial 4](BURSTS.md#search-window-and-long-bursts)).
The ten events have not been matched one by one to Google's six.

| quantity | Breakwater | published |
|---|---|---|
| bursts | 10 (rate 95% CI 2.4–9.2 per 10¹⁰ rounds); 7 in X, 3 in Z | 6 large bursts in 2×10¹⁰ cycles |
| decay time | 517 µs calibrated (462–572); 540 µs pooled raw | 369 ± 6 µs for one example (Fig. 3d); ~400 µs in the text; 400–700 µs in the supplement's fits |
| extent | median 17 of 56 spatial detectors (about 35 qubits on the chain) | roughly 30 qubits |
| holdout (fit on half the experiments, predict the rest) | consistent on count, decay, extent and spread | – |

The published count lies inside the rate interval, and the decay time lies inside the supplement's range.
The 369 µs often quoted is one example burst, not the population.

## Use it

Every event, the method, the holdout and the caveats ship with the package:

```python
from breakwater_qec import burst_presets as bp

cat = bp.catalogue("willow_repetition_2024")
cat["summary"]["decay_us_calibrated"]           # 516.8
for e in cat["events"]:
    print(e["experiment"], e["first_round"], e["peak_z"], e["decay_us"], e["detectors_affected"])

# The fit as a burst for your own circuit (strength is not determined; see the caveats):
b = bp.to_burst("willow_repetition_2024_fit", cycle_time_s=1.1e-6, mm_per_unit=0.5, pitch_mm=1.0,
                x=4, y=4, onset=10, p_depol=0.2)
```

`breakwater presets` lists `willow_repetition_2024_fit` next to the paper-only `willow_repetition_2024`.

## Reproduce it

The archive is 65 GB compressed. Run this on a machine with the disk space; with 20 workers the search
takes about 12 minutes:

```python
import breakwater_qec as bw

r = bw.diagnose_archive(root="google_72Q_repetition_code_d29", cycle_time_us=1.1, null_shots=20000,
                        holdout=True, calibrate=True, workers=20, progress=True)
r.save("willow_fit")
```

or `python research/experiments/burst_fit/google_2024.py ROOT --out OUT --workers 20 --holdout --decode`,
which also re-decodes the shots around each burst. Both found the same 10 events, with identical start
rounds, peak scores and decay times. Use `null_shots=20000`: with the default 4,000 the simulated
threshold comes out higher (6.50 against 6.06), and the weakest event drops out.

## How it was found

The search uses a 50-round window and needs it to persist 3 times. Neighbourhoods are 5 detector
spacings, and each detector's contribution is capped at z = 3. Without the cap, short excursions on one or
two detectors (leaked or TLS-coupled qubits, thousands per experiment) swamp the bursts. The threshold is
z = 6.06, the larger of the data's own score tail and a simulated one, set for 0.05 expected false alarms
over the whole archive. The decay time and extent are then calibrated by re-simulating bursts with the
fitted parameters on the same circuit and correcting the fitter's bias. See [BURSTS.md](BURSTS.md).

As a positive control, bursts of the published size injected into real shots were recovered 8 of 10 times
at p_depol 0.125 and 10 of 10 from 0.175. The control used held-out Z/sample_00.

## Caveats

- **X/sample_39** (peak z 6.44, threshold 6.06) is the likeliest false alarm.
- **Strength is not measured.** The calibrated strength reached the fitter's bound (p_depol 0.5). The
  bursts saturate the detectors they reach (median peak detection probability 0.36), so give a strength
  when you use the fit as a model.
- **Single-event decay fits are noisy** (R² 0.04 to 0.42). Use the pooled or calibrated value.
- **Weaker bursts are missed** below about p_depol 0.1 to 0.15 at this size and duration.
- **Re-decoding** 50 burst shots gave 1 failure with plain matching and 0 with burst-aware matching, and
  0 for both on 199,982 burst-free shots. That's too few to say anything about burst-aware decoding at
  d = 29.
- This is one archive from one device. It agrees with the published rate, decay range and extent. It does
  not identify the bursts' mechanism.

## Weaker bursts, and the X/Z split (registered study)

[`WEAK_BURSTS_01`](https://github.com/Noro-Official/breakwater/blob/main/research/experiments/burst_fit/WEAK_BURSTS_01.json)
asked two questions with rules frozen before anything below the 6.06 reporting level was looked at.
[Full result](https://github.com/Noro-Official/breakwater/blob/main/research/experiments/burst_fit/WEAK_BURSTS_01_results/result.md).

- **There are probably bursts below the reporting level.** Six more broad events score between 4.5 and 6.06, where the null
  data hold none (95% interval 2.2 to 13.1). Allowing for one null event gives p of about 6e-4, a check made after the
  result was seen. So ten is probably an undercount.
- **The X/Z split is not resolved.** 11 events in each basis at 4.5 and above (p = 0.39).
- **This search misses weak bursts.** Of the injected bursts it recovered none at the reporting level up to p_depol 0.15,
  33% at 0.2 and 57% at 0.3. That is much worse than the positive control above, which used a different burst shape. How
  many bursts a search finds depends on the shape it is tested with, so neither figure is a detection efficiency for real ones.

```bash
python research/experiments/burst_fit/weak_bursts.py run google_72Q_repetition_code_d29 --out wb01 --workers 20
python research/experiments/burst_fit/weak_bursts.py analyze wb01
```
