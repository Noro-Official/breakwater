# Running M3 and M4

The runner lives in the package (`breakwater_pacer.campaigns`) and is driven from the CLI. Every step is
resumable: rerun the same command after an interruption and finished work is skipped.

```bash
B=/path/to/bundle   # holds pacer-research/ and lattice-surgery-burst-protection/
O=/path/to/out

breakwater m3 check   --bundle $B --out $O                 # structural checks, layouts, environment
breakwater m3 events  --bundle $B --out $O --pilot         # 24-event pilot bank
breakwater m3 blocks  --bundle $B --out $O --pilot         # pilot trajectories
breakwater m3 analyze --out $O --pilot                     # measured cost and projected wall time

breakwater m3 events  --bundle $B --out $O                 # the frozen 2,400-event bank
breakwater m3 quiet   --bundle $B --out $O                 # burst-free baseline
breakwater m3 blocks  --bundle $B --out $O --workers 2     # the study
breakwater m3 analyze --out $O                             # frozen decision

breakwater status --out $O                                 # progress and which M4 form is unlocked

# then only the form M3 selected; the runner refuses the other
breakwater m4 blocks --form fabricate --program reversed --bundle $B --out $O
breakwater m4 blocks --form sensing --bundle $B --out $O
breakwater report --runs $O
```

Protocols: `packages/breakwater-pacer/src/breakwater_pacer/protocols/m3_chain3_d9.json`, `m4_fabricate_once.json`, `m4_sensing.json`.
