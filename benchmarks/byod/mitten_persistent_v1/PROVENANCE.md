# Synthetic snapshot provenance

- Earlier yarn revision: c6822fb5b15f5a778dd54ffff31b45d1fcc4b0da.
- Newer yarn revision: 1b58edd24e19b6b5da6814fd3a74ebb376b6e90f.
- Both use the same public [300,60,14] code and hook-free check extraction order.
- The earlier and newer placement coordinate files are the corresponding
  public yarn scq_hardware_layouts_HAL placements.
- The synthetic intervention never uses real device records. The ideal
  measurement circuits are built from the published extraction order; these
  are not routed pulse schedules or the authors' published noise model.
- protocol.json is the frozen simulated stress protocol; its SHA-256 is
  recorded in format.json. SHA256SUMS binds both to the complete packed
  records and nominal circuits.
- Fixture inputs derive from MIT-licensed yarn work; YARN_LICENSE retains its
  copyright and permission notice. The replay is separate from the private
  Breakwater research inputs and does not require them.
