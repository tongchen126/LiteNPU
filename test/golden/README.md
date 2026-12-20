# Frozen Golden Corpus (`test/golden/`)

This directory contains the small deterministic **frozen** golden corpus used by
`test/test_golden_corpus.py` and `test/test_oracle_independence.py`:

> **Current status (Phase 7 working tree with Phase 3 P3.S1 oracle-provenance update, uncommitted atop the Phase 6 commit; Phase 7 independently verified PASS host-only — `V-STATIC-P7` `build/refactor/verify/P7/static/report.md`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md`: 169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites; no Phase 7 commit hash claimed; no board/hardware test performed, ORCH post-P7 hardware test pending/separate):** package ABI is v6-only (`package_abi_version=6`); Phase 7 made no `compiler/emulator.py` or golden-corpus change at Phase 7 exit (golden manifest/inputs/outputs remain unchanged there). Historical single-file provenance refreezes — Phase 6 grouped `IM2COL_NEEDED` support (`44a003d4…`) and later post-Phase-7 mixed ONCHIP/DDR slot-6 + padded `FLATTEN_RESHAPE` identity-view hardening (`1ebb6ee5…`) — are **superseded historical single-file `oracle.source_sha256` values**, not current manifest provenance; all frozen `.bin` bytes stayed unchanged in those refreezes. Phase 3 P3.S1 split oracle math into private `compiler/emulator_math.py` and updated manifest provenance to the current multi-file schema: `oracle.source_paths` = `["compiler/emulator.py", "compiler/emulator_math.py"]` (`oracle.source_path` remains the entry module `compiler/emulator.py`), `oracle.source_files` records each file's SHA-256 (`compiler/emulator.py` `102155702dc1cd1b40a723da2575e9468de03f05a1b6fdfacb58d03f1dd93c1c`, `compiler/emulator_math.py` `dd66d838bd89cabd67d085f9d36e8b7635b0efc2008f0b406c0e6f9baa1fd393`), and composite `oracle.source_sha256` is `afaedf1c8e0cc253d8ea0ebbee412755293e6301b7bbd03d4f6bcc99223f2ecb` (SHA-256 over each declared path + NUL + file bytes + NUL, in declared order). All frozen `.bin` bytes stayed unchanged; only manifest provenance changed; fresh `test_golden_corpus` + `test_oracle_independence` runs PASS. Phase 7 retains that clean-room independent oracle/golden chain while adding the generator/loader/emitter/kernel/runtime changes summarized in `docs/README.md` and `docs/verification_guide.md`; the tree has 116 root `test/test_*.py` files (13 Phase 7 suites, 11 later performance/hardening suites, and 2 Phase 2 validator/loader suites listed in `test/README.md`). Historical context: Phase 4 and Phase 5 were independently verified at their phase exits (`V-STATIC-P4`/`V-SIM-P4`, `V-STATIC-P5`/`V-SIM-P5` reports under `build/refactor/verify/`); Phase 5 is committed at `0e4b5da`. Per user directive, `doc/` was left untouched/excluded from this docs pass.

P5.S2–P5.S4 / P6.S1 / P6.S2 / P6.S3 / P6.S4 ownership guards and metrics gates (`OWNERSHIP_RULES` = `ownership_private_field_access`, `ownership_include_direction`, `session_shell_ownership`, `single_error_diag_owner_failures`, `runtime_probe_direct_field_access`; P6.S1 runner-split include/header matrix; P6.S2 `runtime_caller_allocated` complete-type/narrow-accessor contract and `--stage P6.S2` 8-key active set with informational `runtime_caller_allocated_contract_failures`; P6.S3 `runtime_probe_guard` test/profiling embedded-C probe migration and active `--stage P6.S3` `runtime_probe_direct_field_accesses=0`; P6.S4 representative call-chain/wrapper audit with active `--stage P6.S4`/`--stage P6` 9-key P6 set, `max_public_to_leaf_hops<=3`, `direct_bypass_calls=0`, all 12 representative `call_chains[].complete=true`, no representative `unresolved_calls`, and `ownership_forwarding_only_wrapper_findings()`; `tools/check_layers.py`, `tools/ownership_metrics.py`, `test/test_ownership_rules.py`) are unrelated host static checks and leave the frozen golden manifest/inputs/outputs and oracle provenance unchanged.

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
unchanged; the P3.S1 multi-file provenance update likewise changed only manifest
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
