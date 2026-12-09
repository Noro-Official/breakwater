# Shot-level coupling between arms (d = 13 population study)

Measured with `breakwater coupling` from per-shot failure bits (2,400 task pairs, 1,024 shots each).
A ratio of 1 means shots fail together exactly as often as independent samples would.

| pair | tasks | shots | joint failures | expected if independent | ratio | phi (within task) |
|---|---|---|---|---|---|---|
| layouts deep vs typed_K7, decoder D0C | 2400 | 2,457,600 | 94,446 | 94,001 | 1.005 | 0.003 |
| layouts deep vs typed_K7, decoder FC_comp | 2400 | 2,457,600 | 67,574 | 67,256 | 1.005 | 0.002 |
| decoders D0C vs FC_comp, layout deep | 2400 | 2,457,600 | 106,761 | 76,552 | 1.395 | 0.203 |
| decoders D0C vs FC_comp, layout typed_K7 | 2400 | 2,457,600 | 113,751 | 84,892 | 1.340 | 0.182 |

Layouts are not coupled at the shot level, although they share trajectory seeds: pairing holds at the
event level only, and independent within-event resampling is correct for layout contrasts. Decoders
reading the same sampled shots are coupled, so decoder-vs-decoder differences need paired shot
resampling; independent resampling would overstate their uncertainty.
