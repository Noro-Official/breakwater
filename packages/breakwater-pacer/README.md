# breakwater-pacer

The research side of Breakwater: the code that checks, reruns and reports
[PACER](https://arxiv.org/abs/2611.14583)'s own studies. **You do not need it to use Breakwater** on your
circuits, decoders or data.

It adds the `breakwater research` commands: `verify`, `robustness`, `coupling`, `anchor`, `report`, `ingest`,
`headroom`, `confirm`, `m3`, `m4`, `status`, `regenerate` and `rerun-pilot`. Most need PACER's archived data
([lattice-surgery-burst-protection](https://github.com/Noro-Official/lattice-surgery-burst-protection), found
through `BREAKWATER_PACER_ARCHIVE`), and `m3`, `m4`, `confirm`, `regenerate` and `rerun-pilot` need its private
simulator.

```bash
git clone https://github.com/Noro-Official/breakwater && cd breakwater
pip install -e . -e packages/breakwater-pacer
breakwater research verify
```

Work from a checkout: several commands read or write `docs/results/` and `research/` in the repository.

Until 0.14 these modules were part of `breakwater_qec`. `breakwater_qec.campaigns` is now
`breakwater_pacer.campaigns`, and likewise for `archive`, `chain_campaign`, `coupling`, `golden`, `headroom`,
`ingest`, `m3_analysis`, `m4_analysis`, `model_comparison`, `protocol_analysis`, `protocols`, `regenerate`,
`report`, `rerun` and `robustness`. The frozen protocol files moved unchanged, so their hashes still match.
Their text names the old module paths, because frozen protocols are never edited.
