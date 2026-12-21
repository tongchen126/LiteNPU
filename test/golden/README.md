# Frozen Golden Corpus (`test/golden/`)

This directory contains the small deterministic **frozen** golden corpus used by
`test/test_golden_corpus.py` and `test/test_oracle_independence.py`:

> **Current status:** Package ABI is v6-only (`package_abi_version=6`). Phases P1–P9 are committed (P1 `4dcd0dc` … P9 `c5d2920`); Phase 10 cleanup (P10.S1) and documentation closeout (P10.S2) are complete and staged for the final Phase 10 commit of this refactor series; final phase-exit verification and the Phase 10 commit remain integrator-owned (see git history and phase reports; no P10 commit hash is claimed here). P8.S2 refreshed only `manifest.json` oracle provenance for the generated-constants-only clean-room emulator (`compiler/emulator.py`; `compiler/emulator_math.py` unchanged) while all frozen `.bin` bytes stayed unchanged. Phase 3 P3.S1 split oracle math into private `compiler/emulator_math.py` and established the current multi-file schema: `oracle.source_paths` = `["compiler/emulator.py", "compiler/emulator_math.py"]` (`oracle.source_path` remains the entry module `compiler/emulator.py`), `oracle.source_files` records each file SHA-256 (`compiler/emulator.py` `fe91be597ed5c675a99897884d8e50f929f1566d816c04e1c9b05557d9a8b7c4`, `compiler/emulator_math.py` `dd66d838bd89cabd67d085f9d36e8b7635b0efc2008f0b406c0e6f9baa1fd393`), and composite `oracle.source_sha256` is `9519848fef86b3170e1e6c3c86a370ac864d7426edccc162bd6aa6ca30981e0f` (SHA-256 over each declared path + NUL + file bytes + NUL, in declared order). Later cleanup (`P10.S1`) rejected deleting emulator dead helpers because this manifest pins their SHA-256; no golden `.bin`/manifest bytes changed in P10. Current tree counts: 117 root `test/test_*.py`, 42 `driver/common/*.c`, raw `stride|STRIDED|PAD64` grep 25/42 informational, 22 baseline entries, `check_layers.py` `findings=98 baselined=98 non_baselined=0`, profiling source-pattern audit 27 patterns across 9 files. Historical single-file `oracle.source_sha256` refreezes (`44a003d4…`, `1ebb6ee5…`) are superseded and not current provenance. See [`../../docs/software_stack_cleanup_audit.md`](../../docs/software_stack_cleanup_audit.md).



- `manifest.json` — schema/version manifest with model recipes, sample seeds,
  feature masks, oracle provenance (`oracle.kind`/`module`/`entrypoint`,
  `package_abi_version=6`, `source_path`, `source_paths`, per-file
  `source_files` SHA-256 entries, composite `source_sha256`, refreeze
  command/note), byte lengths, and SHA-256 hashes of frozen inputs/outputs;
- `inputs/*.bin`, `outputs/*.bin` — tiny raw quantized byte files (no ONNX or
  package `.bin` blobs are committed).

Expected outputs were generated once from the v6 compiler public API
(`litenpu.compiler.compile_onnx_to_package`) and the independent v6 package-only
numpy oracle (`litenpu.compiler.emulator.GoldenTileEmulator`) and are never
generated, rewritten, or refreshed automatically by unit tests. Tests verify the
frozen bytes against the current v6 numpy oracle at 0 ULP, check all sizes/hashes,
manifest package ABI 6 and oracle provenance (`source_path`, `source_paths`,
per-file `source_files` SHA-256 entries, and composite `source_sha256`), and
detect tampering (including helper-source hash drift, `source_paths` mismatch,
input/output byte tampering, and missing/invalid manifest fields). Prior
historical provenance-only refreezes (Phase 6 grouped-im2col and later mixed
ONCHIP/DDR slot-6 + padded `FLATTEN_RESHAPE` hardening) left frozen `.bin` bytes
unchanged; the P3.S1 multi-file provenance update and the P8.S2
generated-constants-only emulator source-provenance refresh likewise changed only manifest
provenance. Any further oracle/model/golden change still requires the explicit
refreeze workflow below.

## Explicit Re-freeze Workflow

Only an intentional oracle/model/golden update should regenerate this corpus,
in a dedicated commit with an explicit flag (never run by tests):

```sh
python3 test/golden/freeze_corpus.py --refreeze
```

Running `test/golden/freeze_corpus.py` without `--refreeze` refuses to write and
exits non-zero (status 2). With `--refreeze`, the generator rewrites
`manifest.json` and the frozen `inputs/`/`outputs/` from the public compiler
compile API, the v6 numpy oracle (`GoldenTileEmulator`), and the deterministic
model/input builders; it computes `source_paths`/`source_files` and the composite
`source_sha256` over the declared oracle source order
(`ORACLE_SOURCE_RELS = ("compiler/emulator.py", "compiler/emulator_math.py")`).
It never imports plan/layout/emitter/packer internals or the mock plan runtime.
