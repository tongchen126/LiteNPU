# Frozen Golden Corpus (`test/golden/`)

This directory contains the small deterministic **frozen** golden corpus used by
`test/test_golden_corpus.py` and `test/test_oracle_independence.py`:

> **Current status (Phase 6 working tree, uncommitted atop Phase 5 commit `0e4b5da`;
> implementation, tests, and docs complete and independently verified PASS — `V-STATIC-P6`
> `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`;
> ready for the Phase 6 commit — commit hash not claimed):** package
> ABI is v6-only (`package_abi_version=6`). Phase 6 intentionally updated `compiler/emulator.py`
> to materialize/read grouped `IM2COL_NEEDED` per-group scratch, which changed the oracle source
> digest; only the manifest's `oracle.source_sha256` was explicitly refrozen (`44a003d4…`) via
> the dedicated refreeze workflow while all frozen `.bin` input/output bytes remained unchanged.
> Fresh independent `V-SIM-P6` runs of `test_golden_corpus` + `test_oracle_independence` PASS
> (14/14 tests), confirming the current oracle still reproduces the frozen bytes at 0 ULP;
> implementation evidence remains under `build/refactor/P6/GROUPED_IM2COL/`. Independent
> `V-STATIC-P6` reported zero blocking defects; non-blocking notes: pre-existing RV32 div helpers
> in unchanged `litenpu_layout.o`/`litenpu_session_io.o` are not introduced by Phase 6, kernel
> table-driven validator migration/exemption remains Phase 7, 3 new suites carry conditional
> host-compiler skip guards (0 executed skips), and unrelated `.gitignore` + an unrelated
> untracked coupling-plan note are excluded from the Phase 6 commit.
> Historical context: Phase 4 and Phase 5 were independently verified at their phase exits
> (`V-STATIC-P4`/`V-SIM-P4`, `V-STATIC-P5`/`V-SIM-P5` reports under `build/refactor/verify/`);
> Phase 5 is committed at `0e4b5da`. The tree has 90 root `test/test_*.py` files.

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
manifest package ABI 6/source SHA provenance, and detect tampering. The Phase 6
grouped-im2col oracle change was an intentional provenance-only refreeze (frozen
`.bin` bytes unchanged); any further oracle/model/golden change still requires the
explicit refreeze workflow below.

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
