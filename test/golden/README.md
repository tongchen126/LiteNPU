# Frozen Golden Corpus (`test/golden/`)

This directory contains the small deterministic **frozen** golden corpus used by
`test/test_golden_corpus.py` and `test/test_oracle_independence.py`:

- `manifest.json` — schema/version manifest with model recipes, sample seeds,
  feature masks, oracle provenance (entrypoint, source SHA-256, package ABI
  version), byte lengths, and SHA-256 hashes of frozen inputs/outputs;
- `inputs/*.bin`, `outputs/*.bin` — tiny raw quantized byte files (no ONNX or
  package `.bin` blobs are committed).

Expected outputs were generated once from the v5 numpy oracle
(`compile_onnx_to_package` + `GoldenTileEmulator`) and are never generated,
rewritten, or refreshed automatically by unit tests. Tests verify the frozen
bytes against the current numpy oracle at 0 ULP, check all sizes/hashes, and
detect tampering.

## Explicit Re-freeze Workflow

Only an intentional oracle/model/golden update should regenerate this corpus,
in a dedicated commit with an explicit flag (never run by tests):

```sh
python3 test/golden/freeze_corpus.py --refreeze
```

Running `test/golden/freeze_corpus.py` without `--refreeze` refuses to write and
exits non-zero. The generator imports only the numpy oracle/model/input builders
and never imports v6 plan/layout primitives or the mock plan runtime.
