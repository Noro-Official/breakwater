# Campaign A — radiation-aware layout study

## Matched-cost exposure screen

I reproduced the near-equal conventional-cost screening from Yucheng He's public `qec-embedding` HAL comparison data. Source data commit: `2a8a95026ed4cc48f96afb62cfa2166744ef484b`; HAL commit used by the original analysis: `6fa604d0e2d526fd782f2eeb4c0f2de9cbc3088f`. There are 20 code-and-seed groups with one spectral, one MDS and one spring result. The four tightest matched triplets are:

| code / seed | HAL complexity range as % of minimum |
|---|---:|
| rad3_3 / 0 | 0.286% |
| gt2 / 0 | 0.819% |
| gt2 / 1 | 0.915% |
| gt32 / 0 | 1.420% |

I regenerated the 12 pre-routing placements for those four groups and evaluated four circular burst radii (1–4 pitches), producing 48 exposure profiles. At the largest radius, the static uncorrectable areas were:

| code / seed | Spectral | MDS | Spring |
|---|---:|---:|---:|
| rad3_3 / 0 | 46.37 mm² | 76.79 mm² | 95.63 mm² |
| gt2 / 0 | 74.89 mm² | 73.32 mm² | 78.03 mm² |
| gt2 / 1 | 74.89 mm² | 73.32 mm² | 80.84 mm² |
| gt32 / 0 | 0 mm² | 0 mm² | 0 mm² |

The `rad3_3` triplet is a promising discriminator: spectral and spring differ by 49.26 mm² (about 2.1×) despite only 0.286% difference in HAL complexity. The other selected groups have smaller differences at this radius, and `gt32` has zero modeled uncorrectable area in all three placements. These are geometric erasure-screen results before HAL routing. They do not establish fewer circuit-level logical failures or a generally superior embedding method.

The [CSV](matched_radiation_top4/static_exposure.csv), [JSON](matched_radiation_top4/static_exposure.json), [run manifest](matched_radiation_top4/run_manifest.json), and per-placement JSON files are included. The figure shows the radius-four comparison:

![Static exposure for the four matched layout groups](matched_radiation_top4/static_exposure_top4.png)

I then extended the same screen to all 20 matched groups: 60 placements and 240 profiles across all nine codes. At four pitches, 19 of 20 groups have a nonzero spread among the three embedding methods; 14 groups differ by more than 20 mm². The largest spread is 161.26 mm² for `qtD8_3` (seeds 0 and 1), where MDS is lower than spectral. The full heatmap and group-level values are included below; every row is still a pre-routing geometric screen.

![Radius-four static exposure across all 20 matched groups](matched_radiation_all20/static_exposure_all20_radius4.png)

See the full [240-profile CSV](matched_radiation_all20/static_exposure.csv), [all-20 run manifest](matched_radiation_all20/run_manifest.json), and [radius-four group summary](matched_radiation_all20/radius4_summary.csv).

The coordinate reconstructions derive from the public qEC embedding and HAL repositories. Their MIT license notices are included in [licenses/](licenses/).

## Reproduction

The scripts `rebuild_and_expose.py`, `plot_static_exposure.py`, and `summarize_radiation_all20.py` are included. The first uses the public qEC checkout, the pinned HAL checkout and Breakwater's existing `PlacedCode`/exposure model. It reconstructs check coordinates by verified numbering/support matching and labels every result as pre-routing. A `hal` Conda environment with `qldpc 0.0.28` was available locally, so the previous native-build blocker did not apply.

```powershell
python rebuild_and_expose.py `
  --repo <qec-embedding> `
  --hal <HAL-shallow> `
  --breakwater-src <probe-track>/src `
  --matched-csv <qec-embedding>/data/hal_comparison/hal_runs.csv `
  --out matched_radiation_top4 `
  --groups rad3_3:0,gt2:0,gt2:1,gt32:0 `
  --radius-pitches 1,2,3,4

python plot_static_exposure.py --input matched_radiation_top4/static_exposure.csv --output matched_radiation_top4/static_exposure_top4.png
```

The original embedding-cost comparison and figure are [here](matched_embedding_costs.csv) and [here](matched_cost_figure.png). Existing Breakwater HAL-RISE evidence is also included: across 50 layouts each for `[[24,4,4]]`, `[[42,6,6]]`, and `[[72,8,8]]`, routing retained all 150 refined placements; mean static uncorrectable area at four pitches changed 44.8→23.0, 22.2→10.0, and 1.6→0.0 mm² respectively. That separate layout pool does not replace the matched-code study.

## Remaining study

The next decisive step is to route selected matched layouts and run paired circuit-level comparisons under ordinary, estimated-burst, and informed decoding. That needs a routed export adapter and larger matched-shot simulations. The current package provides a reproducible pre-routing comparison; author review and upstream integration remain open.
