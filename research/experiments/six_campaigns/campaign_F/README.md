# Willow evidence commons — first raw-data sample

The package now has three distinct Willow records: the original 2024 example event, the 2026 distance-29 catalogue as reported in a preprint, and one independently scanned run from the public 105-qubit surface-code archive. The distance-29 paper summary remains separate from the raw-data sample; their event counts, recovery times, and mechanisms are not pooled.

## Public 105Q sample

Zenodo record 13273331 includes `google_105Q_surface_code_d3_d5_d7.zip` (5,716,907,033 bytes) and three other archives. Its ZIP member list contains 9,959 files. Instead of fetching or unpacking the full archive, I read one run (`d7_at_q6_7/X/r250`) through HTTP byte ranges: 50,000 shots, 250 cycles per shot, 12,000 detectors per shot. Raw members were not retained in this output package.

A count-only scan of the stored shot sequence found two candidate windows using a 100-shot rolling count, median/MAD threshold z > 5, and a 2,000-shot merge gap. Their peak scores were z = 5.86 and 10.36; a deterministic shuffled-order control found none. The sample's lag-1 count correlation was 0.237. These are syndrome-count anomalies, not confirmed radiation impacts. Shot acquisition order is not guaranteed by the archive README, so the temporal interpretation remains assumed.

The [machine-readable commons record](willow_105q_sample_record.json) includes the two windows and their uncertainty limits. The [scan output](willow_105q_sample_scan.json) and [archive member manifest](willow_105q_archive_manifest.json) are included. The [byte-range ZIP reader](remote_range_zip.py) and [event scanner](scan_willow_surface_archive.py) reproduce the access pattern without storing the whole archive.

## Distance-29 evidence

The 2026 preprint reports 23 extended distance-29 events, including six large events and 17 weaker events, with 0.2–1.1 ms decay for the six large events. Its raw repetition-code ZIP is 65,033,044,069 bytes and was not fetched. This remains a paper-summary-only record. The original 2024 paper's 369 ± 6 μs result is a single example event and is stored separately.

Files:

- `commons_record.schema.json`: versioned JSON Schema for future evidence records.
- `willow_2024_record.json`: the 2024 example event.
- `willow_distance29_record.json`: 2026 preprint summary, not raw-data reproduced.
- `willow_105q_sample_record.json`: one independently scanned 105Q run.
- `willow_105q_sample_scan.json`: candidate windows and run-level statistics.
- `willow_105q_archive_manifest.json`: remote ZIP member names, sizes, and CRC32 values.

Sources: [arXiv:2612.09243](https://arxiv.org/abs/2612.09243), [Zenodo dataset 10.5281/zenodo.13273331](https://zenodo.org/records/13273331). The archive is licensed CC BY 4.0.
