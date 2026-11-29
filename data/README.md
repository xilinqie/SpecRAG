# Data directory

No dataset is distributed in this repository.

- **MSD:** download the official archive from
  <https://zenodo.org/records/14770232> and follow the
  [extraction instructions](../README.md#datasets-and-models).
- **SDBS:** obtain spectra through <https://sdbs.db.aist.go.jp/> in accordance
  with AIST's current disclaimer. Automated or large-scale collection is not
  provided or endorsed here.

Expected local paths are:

```text
data/msd/                  extracted MSD parquet shards
data/sdbs/src-test.txt     legally obtained aligned SDBS spectral export
data/sdbs/tgt-test.txt     aligned tokenized SMILES export
```

All files below `data/` except this README are ignored by Git.
