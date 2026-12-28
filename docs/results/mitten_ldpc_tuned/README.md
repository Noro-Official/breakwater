# Tuned ldpc baselines on the Mitten burst replay

Two quiet ldpc decoders run with `breakwater bench byod-decode` on all 16,128 records of
`benchmarks/byod/mitten_persistent_v1`, with the bundled baseline's inputs (the nominal quiet detector error
model projected onto the 600 matching-basis detectors) and ldpc 2.2.8 minimum-sum BP.

- `bposd_bp1000.npz`: BP+OSD-0 with 1000 BP iterations. 1,281/10,752 burst failures (11.91%), 0 background.
- `lsd0_bp32.npz`: BP+LSD-0 with 32 BP iterations, the `byod-decode` default. 2,515/10,752 (23.39%), 0 background.
- `leaderboard.json`: `byod-leaderboard` output with both added to the five bundled baselines.
- `timing.json`: decode-time statistics from the runs, 4 worker processes on one machine.

Rerun:

~~~sh
D=benchmarks/byod/mitten_persistent_v1
breakwater bench byod-decode "$D" tuned --jobs 4 \
  --decoder bposd_bp1000=bposd,max_iter=1000 \
  --decoder lsd0_bp32=bplsd
breakwater bench byod-leaderboard "$D" \
  --submission bposd_bp1000=tuned/bposd_bp1000.npz \
  --submission lsd0_bp32=tuned/lsd0_bp32.npz
~~~
