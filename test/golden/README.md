# Frozen Golden Corpus (`test/golden/`)

This directory contains the small deterministic **frozen** golden corpus used by
`test/test_golden_corpus.py` and `test/test_oracle_independence.py`:

> **Current status (Phase 7 working tree, uncommitted atop the Phase 6 commit; Phase 7 independently verified PASS host-only — `V-STATIC-P7` `build/refactor/verify/P7/static/report.md`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md`: 169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites; no Phase 7 commit hash claimed; no board/hardware test performed, ORCH post-P7 hardware test pending/separate):** package ABI is v6-only (`package_abi_version=6`); Phase 7 made no `compiler/emulator.py` or golden-corpus change (golden manifest/inputs/outputs remain unchanged at Phase 7 exit). Phase 6 intentionally updated `compiler/emulator.py` for grouped `IM2COL_NEEDED` support and explicitly refroze only `oracle.source_sha256` (`44a003d4…`) while all frozen `.bin` bytes stayed unchanged; `V-SIM-P6` independently ran `test_golden_corpus` + `test_oracle_independence` PASS (14/14), and `V-STATIC-P6` reported zero blocking defects. Later post-Phase-7 hardening intentionally updated `compiler/emulator.py` for mixed ONCHIP/DDR slot-6 handling and padded `FLATTEN_RESHAPE` identity-view compaction and again explicitly refroze only `oracle.source_sha256` (`1ebb6ee5…`) via `python3 test/golden/freeze_corpus.py --refreeze` with all frozen `.bin` bytes unchanged; fresh `test_golden_corpus` + `test_oracle_independence` runs PASS (14/14). Phase 7 retains that clean-room independent oracle/golden chain while adding the generator/loader/emitter/kernel/runtime changes summarized in `docs/README.md` and `docs/verification_guide.md`; the tree has 116 root `test/test_*.py` files (13 Phase 7 suites, 11 later performance/hardening suites, and 2 Phase 2 validator/loader suites listed in `test/README.md`). Historical context: Phase 4 and Phase 5 were independently verified at their phase exits (`V-STATIC-P4`/`V-SIM-P4`, `V-STATIC-P5`/`V-SIM-P5` reports under `build/refactor/verify/`); Phase 5 is committed at `0e4b5da`. Per user directive, `doc/` was left untouched/excluded from this docs pass.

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
grouped-im2col oracle change and the later mixed ONCHIP/DDR slot-6 plus padded
`FLATTEN_RESHAPE` identity-view hardening changes were intentional provenance-only
refreezes (frozen `.bin` bytes unchanged); any further oracle/model/golden change
still requires the explicit refreeze workflow below.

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
