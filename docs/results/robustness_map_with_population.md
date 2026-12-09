# Robustness map: comparator vs typed protection

Includes the d = 13 population study (research-branch data).

Cell: who has lower burst-induced excess risk, then the comparator/typed excess-risk ratio.
**T** / **C**: typed / comparator lower under the simultaneous 95% interval across all 164 contrasts in this map (max-|t| critical value 3.75). **t** / **c**: resolved only under the nominal per-contrast interval. **·**: unresolved.
Replicates: event-paired stratified bootstrap, within-event resampling `binomial`.
Verdicts use the simultaneous intervals; the nominal verdict is shown alongside. Oracle decoders are marked; their results are not deployable.

Consistency with observations: not assessed: no observational constraint on these parameters is available yet.

## distance

| comparator | vs | decoder | d=9 | d=13 | verdict (simultaneous) | frontier | nominal verdict |
|---|---|---|---|---|---|---|---|
| shallow | typed_paper | D0 | T 1.60 | t 18.79 | typed lower where resolved | — | typed robustly lower |
| shallow | typed_paper | D0C | T 3.58 | t 80.96 | typed lower where resolved | — | typed robustly lower |
| shallow | typed_paper | F (oracle) | T 1.39 | t 8.10 | typed lower where resolved | — | typed robustly lower |
| shallow | typed_paper | FC (oracle) | T 2.32 | t 20.08 | typed lower where resolved | — | typed robustly lower |
| deep | typed_paper | D0 | T 1.36 | t 1.65 | typed lower where resolved | — | typed robustly lower |
| deep | typed_paper | D0C | T 1.62 | t 3.15 | typed lower where resolved | — | typed robustly lower |
| deep | typed_paper | F (oracle) | T 1.28 | · 0.96 | typed lower where resolved | — | typed lower where resolved |
| deep | typed_paper | FC (oracle) | T 1.43 | · 1.12 | typed lower where resolved | — | typed lower where resolved |

## report_scale

| comparator | vs | decoder | 0 | 0.25 | 0.5 | 1 | 2 | verdict (simultaneous) | frontier | nominal verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| shallow | typed_paper | D0 | · 1.23 | · 1.26 | · 1.32 | t 1.51 | T 3.20 | typed lower where resolved | — | typed lower where resolved |
| shallow | typed_paper | F (oracle) | · 1.28 | · 1.31 | · 1.30 | t 1.47 | T 3.00 | typed lower where resolved | — | typed lower where resolved |
| deep | typed_paper | D0 | · 1.10 | · 1.15 | · 1.16 | · 1.25 | t 1.47 | unresolved everywhere | — | typed lower where resolved |
| deep | typed_paper | F (oracle) | · 1.11 | · 1.13 | · 1.12 | · 1.16 | · 1.25 | unresolved everywhere | — | unresolved everywhere |
| memory | typed_paper | D0 | · 1.10 | · 1.23 | t 1.42 | t 2.58 | t 7.57 | unresolved everywhere | — | typed lower where resolved |
| memory | typed_paper | F (oracle) | · 1.11 | · 1.24 | · 1.52 | T 2.77 | t 9.35 | typed lower where resolved | — | typed lower where resolved |
| priority | typed_paper | D0 | t 1.34 | t 1.57 | T 1.90 | T 3.13 | T 5.59 | typed lower where resolved | — | typed robustly lower |
| priority | typed_paper | F (oracle) | · 1.38 | · 1.47 | t 1.55 | T 1.88 | T 2.54 | typed lower where resolved | — | typed lower where resolved |
| universal* | typed_paper | D0 | c 0.64 | c 0.62 | c 0.60 | c 0.55 | C 0.48 | comparator lower where resolved | — | comparator robustly lower |
| universal* | typed_paper | F (oracle) | · 0.71 | · 0.69 | · 0.64 | · 0.63 | c 0.55 | unresolved everywhere | — | comparator lower where resolved |

## duration_cap

| comparator | vs | decoder | 2 | 5 | 10 | 20 | uncapped | verdict (simultaneous) | frontier | nominal verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| shallow | typed_paper | D0 | · 1.70 | · 0.60 | · 1.19 | t 1.40 | t 1.51 | unresolved everywhere | — | typed lower where resolved |
| shallow | typed_paper | F (oracle) | · 1.62 | · 0.51 | · 1.12 | · 1.31 | t 1.47 | unresolved everywhere | — | typed lower where resolved |
| deep | typed_paper | D0 | · 1.33 | · 0.81 | · 1.19 | · 1.30 | · 1.25 | unresolved everywhere | — | unresolved everywhere |
| deep | typed_paper | F (oracle) | · 1.21 | · 0.83 | · 1.24 | · 1.20 | · 1.16 | unresolved everywhere | — | unresolved everywhere |
| memory | typed_paper | D0 | · 1.28 | · 0.49 | · 1.41 | t 2.36 | t 2.58 | unresolved everywhere | — | typed lower where resolved |
| memory | typed_paper | F (oracle) | · 0.93 | · 0.41 | · 1.20 | t 2.47 | T 2.77 | typed lower where resolved | — | typed lower where resolved |
| priority | typed_paper | D0 | · 1.47 | · 0.96 | t 1.79 | T 2.40 | T 3.13 | typed lower where resolved | — | typed lower where resolved |
| priority | typed_paper | F (oracle) | · 1.32 | · 0.99 | · 1.56 | t 1.71 | T 1.88 | typed lower where resolved | — | typed lower where resolved |
| universal* | typed_paper | D0 | · 2.01 | · 0.68 | · 0.53 | c 0.56 | c 0.55 | unresolved everywhere | — | comparator lower where resolved |
| universal* | typed_paper | F (oracle) | · 1.93 | · 0.79 | · 0.68 | · 0.68 | · 0.63 | unresolved everywhere | — | unresolved everywhere |

## footprint

| comparator | vs | decoder | 0.7 | 1 | 1.4 | 2 | verdict (simultaneous) | frontier | nominal verdict |
|---|---|---|---|---|---|---|---|---|---|
| shallow | typed_paper | D0 | t 2.84 | t 1.51 | · 1.34 | · 1.03 | unresolved everywhere | — | typed lower where resolved |
| shallow | typed_paper | F (oracle) | t 2.92 | t 1.47 | · 1.24 | · 1.08 | unresolved everywhere | — | typed lower where resolved |
| deep | typed_paper | D0 | t 1.32 | · 1.25 | t 1.47 | · 1.27 | unresolved everywhere | — | typed lower where resolved |
| deep | typed_paper | F (oracle) | · 1.41 | · 1.16 | t 1.51 | · 1.28 | unresolved everywhere | — | typed lower where resolved |
| memory | typed_paper | D0 | t 5.49 | t 2.58 | t 1.68 | · 1.01 | unresolved everywhere | — | typed lower where resolved |
| memory | typed_paper | F (oracle) | T 6.91 | T 2.77 | t 1.78 | · 1.00 | typed lower where resolved | — | typed lower where resolved |
| priority | typed_paper | D0 | T 4.34 | T 3.13 | T 2.90 | T 1.91 | typed robustly lower | — | typed robustly lower |
| priority | typed_paper | F (oracle) | T 1.99 | T 1.88 | T 2.34 | t 1.70 | typed lower where resolved | — | typed robustly lower |
| universal* | typed_paper | D0 | C 0.48 | c 0.55 | c 0.52 | c 0.46 | comparator lower where resolved | — | comparator robustly lower |
| universal* | typed_paper | F (oracle) | c 0.51 | · 0.63 | · 0.61 | c 0.48 | unresolved everywhere | — | comparator lower where resolved |

## protected_count

| comparator | vs | decoder | 117 | 123 | 132 | 150 | 168 | 204 | verdict (simultaneous) | frontier | nominal verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| shallow (168) | typed (n) | D0C | · 0.91 | · 1.22 | · 1.49 | t 2.47 | t 3.13 | T 6.82 | typed lower where resolved | — | typed lower where resolved |

Note: typed matches shallow-168 at 118.8 (117.0-133.1) protected ancillas; 28% of replicates sit at the lowest swept count.

## d13_population

| comparator | vs | decoder | d=13 | verdict (simultaneous) | frontier | nominal verdict |
|---|---|---|---|---|---|---|
| deep | typed_K7 | D0C | · 0.90 | unresolved everywhere | — | unresolved everywhere |
| deep | typed_K7 | FC_comp (oracle) | · 0.97 | unresolved everywhere | — | unresolved everywhere |

Note: research-branch data; typed_K7 is the population study's typed variant.

\* universal: all ancillas protected (reference ceiling, not budget-matched).

## Layout x decoder information

Does giving the decoder the realised event (oracle) change the gap between a placement and typed? Gaps are comparator minus typed excess risk; the interaction is the oracle gap minus the background gap. Nominal 95% intervals; the two decoders read the same shots, so independent within-event resampling errs wide here.

| cohort | comparator | decoders | gap, background | gap, oracle | interaction | reading |
|---|---|---|---|---|---|---|
| d=9 precision | shallow | D0 → F | 4.21e-04 (2.91e-04, 5.72e-04) | 1.75e-04 (1.22e-04, 2.66e-04) | -2.46e-04 (-3.31e-04, -1.35e-04) | information narrows the gap |
| d=9 precision | shallow | D0C → FC | 6.17e-04 (4.94e-04, 7.55e-04) | 1.81e-04 (1.28e-04, 2.37e-04) | -4.36e-04 (-5.29e-04, -3.55e-04) | information narrows the gap |
| d=9 precision | deep | D0 → F | 2.52e-04 (1.88e-04, 3.24e-04) | 1.26e-04 (8.53e-05, 1.66e-04) | -1.26e-04 (-1.86e-04, -7.19e-05) | information narrows the gap |
| d=9 precision | deep | D0C → FC | 1.49e-04 (1.14e-04, 1.88e-04) | 5.96e-05 (4.05e-05, 7.87e-05) | -8.96e-05 (-1.24e-04, -5.97e-05) | information narrows the gap |
| d=13 precision | shallow | D0 → F | 4.65e-04 (2.06e-04, 8.20e-04) | 1.01e-04 (4.14e-05, 1.75e-04) | -3.64e-04 (-6.53e-04, -1.55e-04) | information narrows the gap |
| d=13 precision | shallow | D0C → FC | 4.26e-04 (1.88e-04, 7.57e-04) | 5.56e-05 (2.27e-05, 9.57e-05) | -3.71e-04 (-6.68e-04, -1.58e-04) | information narrows the gap |
| d=13 precision | deep | D0 → F | 1.70e-05 (2.74e-06, 3.39e-05) | -6.13e-07 (-8.82e-06, 8.54e-06) | -1.76e-05 (-3.46e-05, -2.48e-06) | information narrows the gap |
| d=13 precision | deep | D0C → FC | 1.14e-05 (4.30e-06, 1.90e-05) | 3.55e-07 (-3.18e-06, 3.71e-06) | -1.11e-05 (-1.90e-05, -3.89e-06) | information narrows the gap |
| d=9 regime (nominal model) | shallow | D0 → F | 3.81e-04 (1.66e-04, 8.73e-04) | 2.20e-04 (4.46e-05, 5.12e-04) | -1.61e-04 (-4.97e-04, 4.32e-05) | unresolved |
| d=9 regime (nominal model) | deep | D0 → F | 1.88e-04 (-3.23e-05, 4.15e-04) | 7.63e-05 (-1.04e-04, 2.57e-04) | -1.12e-04 (-3.31e-04, 1.02e-04) | unresolved |
| d=9 regime (nominal model) | memory | D0 → F | 1.18e-03 (6.77e-04, 2.00e-03) | 8.20e-04 (5.23e-04, 1.31e-03) | -3.60e-04 (-8.77e-04, 7.26e-07) | unresolved |
| d=9 regime (nominal model) | priority | D0 → F | 1.60e-03 (1.22e-03, 2.01e-03) | 4.07e-04 (2.23e-04, 5.99e-04) | -1.19e-03 (-1.56e-03, -8.38e-04) | information narrows the gap |
| d=13 population | deep | D0C → FC_comp | -3.63e-03 (-6.10e-03, 5.10e-04) | -6.66e-04 (-4.13e-03, 5.83e-04) | 2.96e-03 (-1.00e-03, 4.38e-03) | unresolved |

## Confirmatory studies

Frozen protocols run on fresh events; reported separately from the simultaneous family above.

| study | comparison | decoder | ratio (95%) | decision |
|---|---|---|---|---|
| dur5_confirmatory (4800 events) | shallow - typed_paper | D0 | 1.06 (0.85-1.30) | unresolved at 4,800 events |
| dur5_confirmatory (4800 events) | memory - typed_paper | D0 | 0.93 (0.75-1.18) | secondary |
| dur5_confirmatory (4800 events) | shallow - typed_paper | F (oracle) | 1.05 (0.77-1.43) | secondary |
| dur5_confirmatory (4800 events) | memory - typed_paper | F (oracle) | 0.89 (0.64-1.23) | secondary |

