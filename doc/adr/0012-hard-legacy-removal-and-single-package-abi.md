# ADR-0012: Hard Legacy Removal, Canonical URI Policy, and Single-Version Package ABI (v6-Only)

- **Date**: 2026-12-16
- **Status**: Accepted (revises ADR-0003 and ADR-0004; operational gates clarified by execution clarification E-01/E-02 in `doc/20261216_litenpu_software_refactor_execution_plan.md`)
- **Implementation status (2026-12-16, Phase 3B complete)**: Phase 3B implementation/cleanup is complete and independently verified (`V-STATIC-P3B` PASS zero remaining defects, `build/refactor/verify/P3B/static/report_r2.md`; `V-SIM-P3B` PASS, `build/refactor/verify/P3B/sim/report_r2.md`, prior full PASS `build/refactor/verify/P3B/sim/report.md`, including post-deletion R1/R2-SIM rerun 0-ULP PASS) and is included in the Phase 3B commit `3696a2a`; decision/historical text below is preserved unchanged. v4/v5 package acceptance-path removal was deferred from Phase 3B to **Phase 4**.
- **Phase 4 implementation status (2026-12-16; working tree; implementation complete and independently verified PASS; ready for the Phase 4 commit — no commit hash claimed)**: the working tree implements the single-version v6-only package switch: `LITENPU_PKG_ABI_VERSION=6` with no `PKG_ABI_VERSION_MIN`/v4-v5 accept paths or old readers; v4/v5/unknown packages reject deterministically with `LITENPU_ERR_BAD_ABI` before payload parsing across compiler/packer/parser/emulator/CLI/C loader; v5 `PackageHeader`/layer descriptors/IO trailer/prepack helpers/`litenpu_pkg_layout64()`/`serialize_package` removed; no v4/v5 acceptance fixtures remain (only clean-reject negatives). Compiler emits single-plan v6 packages (LCP2 `CONSTANTS`/128B `LOP1` `OpRecord`/64B `V6IoRecord`, real 64B `HWTileDesc` templates + width32/width64 `OP_SET_BASE` relocs, `hw_geometry`/`NAMES`/`source_op_index`, `pipe_depth=0`); C runtime supports v6 load/info/IO/capability/admission via zero-allocation `litenpu_plan_loader.c/.h`, while production execution APIs return deterministic `-9 LITENPU_ERR_UNSUPPORTED_OP` pending Phase 5. Independent verification PASSED: `V-STATIC-P4` zero remaining defects (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`; static gates `git diff --check`, `gen_contracts --check`, `check_layers` 138/138/0, strict C99/key py_compile, no RTL/target changes PASS) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; final emulator-flags delta fresh 19/19 tests 0 skips, manifest SHA matches emulator, frozen `.bin` unchanged; prior fresh reused per policy: core gate 238 pass + one documented opt-in `LITENPU_MATRIX_SIM` skip, R1/R2-SIM 3-tier 0-ULP 2 samples/24B, required-5/full-41 matrix 3-tier 0-ULP 41/41, C mock CommandRing 0-ULP, plan budget, build matrix prod/mock/kernel/RV32/boot ROM syntax; no board tests/no large `migen.sim`). Full 41/41 3-tier matrix pass, required-5/W4 proxies pass, 63 test files, one documented opt-in skip; implementation/verification evidence under `build/refactor/P4/` and `build/refactor/verify/P4/`; ready for the Phase 4 commit (no commit hash claimed).
- **Deciders**: Phase 3 software refactor (IMP-ARCH, IMP-BUILD, IMP-TEST, ORCH) with user-approved decisions (2026-12-16C)
- **Related**: `doc/adr/0003-docs-and-legacy-tracking.md`, `doc/adr/0004-backend-uri-policy.md`, `doc/adr/0010-package-plan-diagnostics-and-abi-versioning.md`, `doc/adr/0011-tensor-layout-execution-plan-contract.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md` (§1.3.13, A-04, A-10/A-11, Phase 3A/3B/4/8)

## Context

Phase 1 historically isolated/decoupled legacy LXSL components rather than deleting them because replacement verification paths did not yet exist (ADR-0003). Phase 0 baseline had two parallel runtime/scheduler stacks:

- production `driver/common` path used by Linux `npu://` and `driver/backends/backend_baremetal.c` / `demo/baremetal/main.c`;
- legacy LXSL stack: `firmware/legacy_lxsl/` (moved from `test/baremetal_lxsl/firmware/`), `deploy/legacy_lxsl.py`, `LXSLClient`/framed serial scheduler parser/transport (`deploy/transport.py`, `bench/`, `test/harness/`), old job scheduler ABI v2, `software/src/` (old runtime/scheduler/dispatch/CPU ops/loader/HAL), deprecated `software/__init__.py` helpers, and legacy headers `software/include/litenpu_runtime.h` / `litenpu_scheduler.h`. Harness tiers `c_sw`, `migen_sim`, `xsim`, and `fpga` currently compile/use `software/src` and/or rebuild/use LXSL scheduler firmware.
- Production PCIe boot ROM `software/pcie_boot_rom/` depends on `software/include/litenpu_abi.h` and `litenpu_hal.h` and is **not** legacy.
- Legacy Linux bring-up backends `backend_linux_uio.c` / `backend_pcie.c` and their URIs were already deleted in Phase 1 (ADR-0004).
- Legacy URI aliases `npu_dev://`, `soc://`, `litex://` are still accepted in current tree (Phase 2 baseline) alongside canonical `npu://`, `baremetal://`, and opt-in test-only `mock://`.
- Current package ABI is v5 with minimum accepted v4 (`LITENPU_PKG_ABI_VERSION=5`, `LITENPU_PKG_ABI_VERSION_MIN=4`). Target is single-version v6-only with clean rejection of v4/v5 (ADR-0010/0011).

Accepted user decisions (2026-12-16C):

1. **No board tests before Phase 8 final verification** (`V-HW-FINAL`); all earlier phases use simulation/host tests only. The earlier R2 "production-path board smoke before Phase 3B" gate is replaced by a **simulation-based production-path smoke** (R1 minimal vertical slice `ir,emulator,mockplan` + fast host/simulation runtime smoke, no board dependency).
2. **Legacy support may be dropped before the end**; exact boundary chosen by ORCH: **Phase 3B** deletes legacy LXSL/`software/src`/old headers/URI aliases/legacy harness paths; **Phase 4** removes package ABI v4/v5 acceptance paths together with full v6-only compiler+loader implementation (and clean-reject negative tests); target remains v6-only by end before final Phase 8 verification.
3. Phase 2 keeps current v5 baseline ABI/corruption tests; Phase 3A adds v6 schema/validator + v4/v5 clean-reject negative tests; Phase 4 executes actual v6-only switch.

## Decision

### 1. Hard cutover: no backward compatibility for legacy stack

LiteNPU explicitly drops legacy support with no transitional shims or compatibility flags:

- **Phase 3B deletes from the repository, build, packaging, tests, tools, documentation, and help text**:
  - `firmware/legacy_lxsl/` (including `__init__.py` shim and `firmware/{main.c,linker.ld,Makefile}`);
  - `deploy/legacy_lxsl.py` and all `build_scheduler_firmware()`/legacy firmware generation paths;
  - `LXSLClient`, `encode_lxsl_frame`, framed serial scheduler parser, S-legacy status/job protocol, `--legacy-lxsl` options, and LXSL FPGA/deploy/bench/transport paths;
  - legacy job scheduler ABI v2 (`LITENPU_JOB_ABI_VERSION=2` structures/validation) and `software/include/litenpu_scheduler.h`;
  - `software/src/` old runtime/scheduler/dispatch/CPU ops/loader/SW+HW HAL sources and `software/include/litenpu_runtime.h`;
  - `software/__init__.py` deprecated helpers/packaging (delete file/package if nothing non-legacy remains);
  - legacy harness paths: `c_sw`/`migen_sim`/`xsim`/`fpga` LXSL/`software/src`-based implementations must migrate to the new plan/runtime/mock/emulator path (`mockplan` or registered equivalent) or be explicitly removed and documented in `test/README.md` (no silent skip); final `fpga` tier uses only production `npu://`/`baremetal://` paths.
- No `--legacy-lxsl`, no dual-stack fallback, no shim/alias modules, no packaging of legacy sources/headers/helpers. `setup.py`/manifests/install rules must not package `software/src`, legacy headers, `firmware/legacy_lxsl/`, or `deploy/legacy_lxsl.py`.
- **Retained non-legacy assets**: `software/pcie_boot_rom/` and the headers it requires (`software/include/litenpu_abi.h`, `software/include/litenpu_hal.h`) are production assets and are **not** deleted with legacy cleanup. Any directory relocation (for example to `firmware/pcie_boot_rom/`) requires a separate ADR and reference updates and is not coupled to Phase 3B; Phase 8 final docs/cleanup decide/confirm placement.

### 2. Canonical URI policy (revises ADR-0004)

After Phase 3B, the only accepted schemes are:

| Scheme | Backend / profile | Status |
|---|---|---|
| `npu://`, `npu://<index>`, `npu://<BDF>` (canonical index/BDF forms) | `driver/backends/backend_npu_dev.c` + kernel driver; Linux production | canonical only |
| `baremetal://` | `driver/backends/backend_baremetal.c`; bare-metal RV32 | canonical only |
| `mock://` | `driver/backends/backend_mock.c` + `mock_tile_exec.c`; host test/bench opt-in only (`LITENPU_ENABLE_MOCK_BACKEND=1`) | test-only opt-in |

- **Delete legacy aliases**: `npu_dev://` (alias of `npu://`), `soc://` and `litex://` (aliases of `baremetal://`) are removed from scheme registration, parsing, docs, demos, adapters, tests, and help text in Phase 3B. Unknown/removed schemes fail cleanly with `LITENPU_ERR_NOT_FOUND` (or deterministic unsupported-URI error as frozen in Phase 2/3A); no silent fallback.
- Previously removed Linux bring-up backends/URIs (`uio://`, `linux_uio://`, `devmem://`, `pcie://`, `pcie_linux://`, files `backend_linux_uio.c`/`backend_pcie.c`) remain deleted (ADR-0004) and are never reintroduced as optional/legacy switches.
- Current tree (Phase 2 baseline): aliases are still accepted until Phase 3B; docs distinguish current acceptance from planned deletion (ADR-0004 revised section).

### 3. Single package ABI v6-only and staged acceptance removal

- **Target contract**: compiler/packer/emulator/tools emit/accept only package ABI **v6**; v4/v5 and unknown/future versions are rejected **before payload parsing** with deterministic `LITENPU_ERR_BAD_ABI`; no old reader, no v4/v5 fallback, no compatibility matrix acceptance, no v4/v5 positive acceptance fixtures; only clean-reject negative fixtures remain (ADR-0010/0011). v6 package contains exactly one immutable `ExecutionPlan`, canonical tensor/layout/quant/reloc sections, and `hw_geometry` fingerprint (ADR-0011).
- **Staged implementation boundary** (accepted decision E-02):
  - **Phase 2 (current)**: package ABI remains v5 baseline; current v5 ABI/corruption/baseline tests stay green; no v4/v5 acceptance removal yet.
  - **Phase 3A**: freeze v6 schema/validator/section rules + `ExecutionPlan`/layout/reloc contracts; add **v4/v5 clean-reject negative tests** (schema/validator-level rejection deterministic error) and R1 minimal vertical slice; current v5 path remains as parallel control.
  - **Phase 3B**: execute legacy stack deletion above (legacy LXSL, `software/src`, old headers, URI aliases, legacy harness paths); **do not** remove current v4/v5 package acceptance paths in 3B because full v6 compiler+loader is not yet present. No intermediate statement may claim v4/v5 acceptance is a supported long-term matrix.
  - **Phase 4**: implement full **v6-only compiler + loader** (compiler emits v6 only; packer/emulator/tools/loader accept only v6; remove v4/v5 accept paths and compatibility constants such as `LITENPU_PKG_ABI_VERSION_MIN=4`; single-version parser/emitter switch); end-to-end **v4/v5/unknown/corrupt package clean-reject negative tests** are Phase 4 exit requirements; no v4/v5 acceptance fixtures remain. Target remains v6-only by end before final Phase 8 verification.
- `LITENPU_ERR_BAD_ABI` (existing code) is the canonical rejection code for unsupported package ABI versions; malformed v6 sections use `LITENPU_ERR_BAD_PACKAGE`/`LITENPU_ERR_PLAN_COUNT`/`LITENPU_ERR_BAD_PLAN`/`LITENPU_ERR_BOUNDS`/`LITENPU_ERR_CRC_MISMATCH`; hardware geometry/feature mismatch uses `LITENPU_ERR_HW_CAPS_MISMATCH`. Do not silently downgrade rejection to warning/fallback.

### 4. Deletion gates, verification policy, and rollback

- **No board-level testing before Phase 8** (accepted decision E-01): Phase 0–7 verification uses simulation/host/unit tests (including 0-ULP against numpy emulator/frozen golden corpus and mock/host runtime); board-level smoke/0-ULP evidence is collected only by `V-HW-FINAL` in **Phase 8**. No phase gate before Phase 8 may require board access, and board absence is a Phase 8 `BLOCKED`, not an earlier-phase blocker.
- **Phase 3B pre-gates** (revised E-01, replacing R2 board gate):
  1. Phase 3A exit conditions green (`V-STATIC-P3A`/`V-SIM-P3A`), including contract/negative/schema/lint/oracle checks and `spec/`+`tools/gen_contracts.py --check` (A-03, Phase 2 exit) consistency;
  2. **R1 green**: minimal vertical slice `--tiers ir,emulator,mockplan` 0-ULP equal to numpy oracle, not linking `software/src`, not reusing runtime layout primitives/emitter;
  3. **R2-SIM green**: simulation-based production-path smoke (R1 + fast host/simulation production runtime path, 0-ULP, no `software/src`/LXSL dependency) covering the replacement path; no board dependency (original R2 board smoke gate superseded by E-01);
  4. deletion PR includes post-deletion R1/R2-SIM rerun logs (A-07: replacement path must be executable and green before/after deletion; "delete first, build later" forbidden).
  5. If a gate fails, keep old paths available; do not delete verification paths while replacement is unverified.
- **Phase 3B rollback semantics**: Phase 3A is additive and independently revertible. Phase 3B is **not** independently revertible; rollback requires `git revert` of the deletion commit **and** re-running R1 + R2-SIM (simulation-based production path smoke; no board prerequisite before Phase 8; historical R2 board wording superseded E-01).
- **Phase 8 final gate**: `V-STATIC-P8`, `V-SIM-P8`, and `V-HW-FINAL` pass; repository/packaging/tests show no legacy references, no old URI aliases, no v4/v5 acceptance paths/fallback (only v6-only + clean-reject negative tests); offline install/import check has no legacy modules/local machine paths; `software/pcie_boot_rom/` and its two headers remain; RTL/CSR/CommandRing unchanged. Missing board/tool in Phase 8 is `BLOCKED`, never PASS; `V-HW-FINAL` validates only production `npu://`/`baremetal://` paths.

### 5. Current tree facts and relation to revised ADRs

- **Current tree at Phase 2 doc freeze**: legacy LXSL/firmware/`software/src`/old headers/aliases/legacy harness paths still exist until Phase 3B; `software/pcie_boot_rom` and required headers preserved; current package ABI v5 accepts v4/v5 until Phase 4 switch; `tools/check_layers.py` reports zero non-baselined findings with narrow baseline exceptions for legacy surfaces to be deleted in 3B.
- **ADR-0003**: documentation tracking policy remains (subject to `.gitignore` scoped rules; currently also ignores local harness config `opencode.json`), but its "legacy frozen/isolated, not deleted until parity" clauses are superseded by this ADR's Phase 3B hard deletion; its Phase 1 legacy backend optional/debug clause is superseded by ADR-0004 deletion.
- **ADR-0004**: Linux `backend_npu_dev.c` as sole Linux production backend, bare-metal `backend_baremetal.c`, mock opt-in restriction, and deletion of `backend_linux_uio.c`/`backend_pcie.c` remain; its `npu_dev://` alias and `soc://`/`litex://` alias clauses are superseded (deleted Phase 3B).
- **ADR-0010/0011**: v6-only target/sections/ExecutionPlan/layout/reloc/cardinality remain; ADR-0010 v4/v5 acceptance-removal staging points to Phase 4 per E-02; ADR-0011 defines frozen v6 schema/contracts and Phase 3A/4/5 implementation boundary.

## Consequences

- The repository becomes single-stack: one production runtime/plan path, one package ABI version target, canonical URIs only; maintenance/lint/test surface shrinks and no legacy shim can silently carry old semantics.
- No pre-final board dependency: early phases can be verified fully in simulation/host tests; hardware proof is consolidated in Phase 8 `V-HW-FINAL` without weakening final acceptance.
- Phase 3B removes legacy stacks only after R1/R2-SIM simulation proof; Phase 4 removes v4/v5 acceptance only when full v6 compiler+loader and clean-reject tests land; this avoids a window with neither old nor new verified path.
- Rollback for 3B is intentionally heavier (revert + rerun R1/R2-SIM), while 3A remains additive/revertible.
- Boot ROM production asset remains intact; directory move requires a separate ADR.

## Alternatives Considered

- **Keep legacy LXSL/`software/src` behind `--legacy-lxsl` or optional shim**: rejected; user approved dropping legacy before end; dual stack preserves drift/maintenance/lint surface and contradicts hard-cutover goal.
- **Delete `software/src`/LXSL before R1/R2-SIM proof**: rejected by A-07; risks no verified fallback path; R1 vertical slice + simulation production-path smoke are required pre-gates.
- **Keep board smoke R2 as pre-Phase-3B gate**: rejected by accepted decision E-01 (no board tests before Phase 8 final verification); replaced by simulation-based production-path smoke; final board proof happens once in Phase 8.
- **Remove v4/v5 accept paths in Phase 3B before v6 compiler+loader exists**: rejected; would leave no usable package emission/loading path; v4/v5 acceptance removal moves to Phase 4 with full v6 compiler+loader and clean-reject end-to-end tests.
- **Keep v4/v5 compatibility matrix forever / old readers**: rejected by single-version v6-only target; only clean-reject negative tests/fixtures remain.
- **Delete `software/pcie_boot_rom` together with legacy cleanup**: rejected; it is production PCIe boot path, not legacy; relocation requires separate ADR.

## Verification

- Phase 2: docs restored, ADR 0003–0012 present, `.gitignore` scoped; current v5 baseline tests/ABI/corruption tests green; A-03 generator check/tamper test; public header context typedef/API shape compile tests.
- Phase 3A: v6 schema/validator + v4/v5 clean-reject negative tests, layout/plan/reloc/cardinality/schedule/tile-loop/hw-geometry contract tests, oracle independence/golden corpus, boundary lint, R1 0-ULP; no board tests.
- Phase 3B: static grep/package checks confirm no legacy LXSL/`software/src`/old headers/old aliases in production/build/tests/docs (historical ADR/plan references allowed); build matrix default Linux/bare-metal RV32/host mock; R1 + R2-SIM rerun logs green; `software/pcie_boot_rom/` + two headers retained; no RTL changes; `python3 tools/check_layers.py` zero non-baselined findings.
- Phase 4: v6-only compiler+loader, v4/v5/unknown clean-reject end-to-end negatives, no v4/v5 accept fixtures/paths, diagnostics/strict-hw, coverage matrix real models; Phase 8 final static/sim/hardware (`V-HW-FINAL`, `--load` only) validates production paths and confirms no legacy/v4-v5 acceptance remains.

## References

- `doc/adr/0003-docs-and-legacy-tracking.md`, `doc/adr/0004-backend-uri-policy.md`, `doc/adr/0010-package-plan-diagnostics-and-abi-versioning.md`, `doc/adr/0011-tensor-layout-execution-plan-contract.md`
- `firmware/legacy_lxsl/`, `deploy/legacy_lxsl.py`, `software/src/`, `software/include/litenpu_{abi,hal,runtime,scheduler}.h`, `software/pcie_boot_rom/`
- `driver/backends/linux_backends_init.c`, `driver/backends/backend_npu_dev.c`, `driver/backends/backend_baremetal.c`, `driver/backends/backend_mock.c`
- `doc/COMPATIBILITY.md`, `doc/PRODUCTION_INVENTORY.md`, `doc/ARCHITECTURE.md`
- `doc/20261216_litenpu_software_refactor_execution_plan.md` §1.3.13, A-04, A-10/A-11, Phase 3A/3B/4/8
