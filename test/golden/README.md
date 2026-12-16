# Frozen Golden Corpus (`test/golden/`)

This directory contains the small deterministic **frozen** golden corpus used by
`test/test_golden_corpus.py` and `test/test_oracle_independence.py`:

> **Phase 4 status (working tree; independently verified PASS; ready for the Phase 4 commit — no
> commit hash claimed):** `V-STATIC-P4` PASS zero remaining defects
> (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`) and `V-SIM-P4` PASS
> (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; final
> emulator-flags delta fresh 19/19 tests 0 skips, manifest SHA matches current `compiler/emulator.py`,
> frozen `.bin` files unchanged; prior fresh reused per policy: core gate 238 pass + one documented
> opt-in `LITENPU_MATRIX_SIM` skip, 41/41 3-tier matrix 0-ULP, required-5/W4 proxies pass, C mock
> CommandRing 0-ULP, plan budget, build matrix; no board tests/no large `migen.sim`). Full 41/41 3-tier
sweep passes, required-5/W4 proxies pass, 63 root `test/test_*.py` files, one documented opt-in
skip; Phase 5 production execution remains deferred.

- `manifest.json` — schema/version manifest with model recipes, sample seeds,
  feature masks, oracle provenance (entrypoint, source SHA-256, package ABI
  version), byte lengths, and SHA-256 hashes of frozen inputs/outputs;
- `inputs/*.bin`, `outputs/*.bin` — tiny raw quantized byte files (no ONNX or
  package `.bin` blobs are committed).

Expected outputs were generated once from the v6 compiler public API
(`litenpu.compiler.compile_onnx_to_package`) and the independent v6 package-only
numpy oracle (`litenpu.compiler.emulator.GoldenTileEmulator`) and are never
generated, rewritten, or refreshed automatically by unit tests. Tests verify the
frozen bytes against the current v6 numpy oracle at 0 ULP, check all sizes/hashes,
manifest package ABI 6/source SHA provenance, and detect tampering.

## Explicit Re-freeze Workflow

Only an intentional oracle/model/golden update should regenerate this corpus,
in a dedicated commit with an explicit flag (never run by tests):

```sh
python3 test/golden/freeze_corpus.py --refreeze
```

Running `test/golden/freeze_corpus.py` without `--refreeze` refuses to write and
exits non-zero. The generator imports only the public compiler compile API, the
v6 numpy oracle, and model/input builders; it never imports plan/layout/emitter/
packer internals or the mock plan runtime.
