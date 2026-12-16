# ADR-0003: Authoritative Documentation Tracking and Legacy LXSL Isolation

- **Date**: 2026-12-16
- **Status**: Accepted; **revised by ADR-0012** (2026-12-16) for legacy policy (hard deletion replaces frozen/isolated transition) and **revised by ADR-0004** (Phase 1) for removed Linux bring-up backends.
- **Deciders**: Phase 0 software refactor (IMP-ARCH, IMP-BUILD, ORCH); revised by Phase 2/3 IMP-ARCH/ORCH
- **Related**: `doc/ARCHITECTURE.md`, `doc/adr/0004-backend-uri-policy.md`, `doc/adr/0012-hard-legacy-removal-and-single-package-abi.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md`

## Context

`.gitignore` previously ignored `doc/` broadly, so architecture decisions and compatibility notes were not tracked in the open-source repository. Phase 0 added scoped negations (`doc/*` plus explicit unignores for `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/PRODUCTION_INVENTORY.md`, `doc/adr/**`, and `doc/20261216_litenpu_software_refactor_execution_plan.md`); those authoritative docs are unignored in the working tree but are not yet Git-tracked until the Phase 0 commit. The repository also contains two parallel runtime/scheduler stacks: the production `driver/common` path used by Linux and `demo/baremetal/main.c`, and the legacy LXSL stack (`test/baremetal_lxsl/`, `software/src/`, and related client/firmware references in `deploy/`, `bench/`, and `test/harness/`). Some test tiers (`c_sw`, `migen_sim`, `xsim`, `bench/runners`) still depend on `software/src`; `software/pcie_boot_rom/` depends on headers in `software/include/` and is a production PCIe boot path. Deleting legacy immediately would break existing verification and hardware flows before replacement parity exists.

## Decision

### 1. Docs tracking

- Authoritative documentation lives under `doc/` and is tracked in Git: `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/PRODUCTION_INVENTORY.md`, `doc/adr/0000-template.md` and accepted ADRs (`doc/adr/0001-*.md` through `0012-*.md`), and `doc/20261216_litenpu_software_refactor_execution_plan.md`.
- `.gitignore` scopes `doc/*` with explicit negations for the authoritative paths above so local scratch or unreviewed dated drafts stay ignored while tracked docs remain reachable [current]. Phase 2 has restored the tracked docs and landed ADR 0005–0012; the authoritative docs are Git-tracked and the local harness config `opencode.json` is additionally ignored. No absolute paths in docs or referenced repository paths.
- Date-stamped reports (`doc/2026*_*.md`) are historical reference/archive material, not normative. New durable decisions (ABI/package, backend registry, ownership, directory moves) require a short ADR under `doc/adr/`. Old reports are archived/indexed under `doc/` [planned: Phase 8].
- All docs, commands, and scripts use repository-relative paths and environment variables only; no absolute filesystem paths.

### 2. Legacy LXSL policy — **[SUPERSEDED by ADR-0012]**

> **Revision note (ADR-0012, 2026-12-16C/E-01/E-02)**: The "frozen/isolated, not deleted until parity verified" transition below is historical Phase 0/1 policy and is **superseded**. Phase 3B hard-deletes all legacy LXSL scheduler/firmware/helpers/`software/src`/old runtime+scheduler headers/URI aliases and migrates or removes legacy harness paths, with **no `--legacy-lxsl`**, no transitional shim, and no backward-compatibility obligation. The deletion is gated by R1 + simulation-based production-path smoke (R2-SIM, no board dependency); board-level testing occurs only in Phase 8 `V-HW-FINAL` per accepted decision E-01. `software/pcie_boot_rom/` and the required `software/include/litenpu_abi.h`/`litenpu_hal.h` remain non-legacy production assets. The Phase 1 legacy backends clause below is superseded by ADR-0004 (they were deleted, not made optional). The remaining text is kept for historical context:

- Historical Phase 0/1 isolation intent: LXSL legacy components are frozen and isolated from the production build/default documentation before being removed:
  - `test/baremetal_lxsl/` firmware moved to `firmware/legacy_lxsl/firmware/` (Phase 1); production packaging (`software/__init__.py`, `setup.py`) stopped exporting/packaging it. **[Superseded: Phase 3B deletes `firmware/legacy_lxsl/` entirely; no `--legacy-lxsl` switch is retained.]**
  - `software/src/` was marked deprecated [Phase 1] and retained transitionally for `c_sw`/`migen_sim`/`xsim`/`bench/runners`. **[Superseded: Phase 3B deletes `software/src/`, deprecated `software/__init__.py` helpers, `software/include/litenpu_runtime.h`, `software/include/litenpu_scheduler.h`; harness paths migrate to new plan/runtime/mock/emulator or are removed.]**
  - `software/include/litenpu_abi.h` and `litenpu_hal.h` must not be deleted with legacy cleanup because `software/pcie_boot_rom/` depends on them; header duplication/consolidation with driver/UAPI contracts is handled separately. **[Still current: boot ROM + these two headers are preserved; ABI/CSR alignment is handled in Phase 4/7/8.]**
- **Keep `software/pcie_boot_rom/`**: it is the production PCIe boot path, not legacy. Any future relocation to `firmware/pcie_boot_rom/` requires a separate ADR and reference updates. **[Still current.]**
- Legacy bring-up backends `driver/backends/backend_linux_uio.c` (`uio://`) and `driver/backends/backend_pcie.c` (`pcie://`) become optional/debug, default off (`LITENPU_ENABLE_LEGACY_BACKENDS` or legacy subdirectory) [Phase 1]. **[Superseded by ADR-0004: these source files, registrations, and URIs were deleted outright in Phase 1; no optional legacy backend switch exists.]**
- `deploy/`, `bench/`, and harness references to LXSL scheduler firmware are decoupled with an explicit transitional path; hardware verification must remain usable during cleanup and final hardware acceptance must exercise the refactored production path. **[Superseded by ADR-0012/E-01: transitional LXSL paths are deleted in Phase 3B; no board-level verification is required or permitted before Phase 8 `V-HW-FINAL`; pre-final verification uses simulation/host tests (R1/R2-SIM).]**
- Legacy code must not flow back into production builds/sources; `tools/check_layers.py` enforces `production_legacy_lxsl_reference` checks across production source/build files (with narrow baseline exceptions in `tools/architecture_baseline.json` for existing surfaces to be removed in Phase 3B) [current]. **[Still current: baseline exceptions are deleted with the legacy surfaces in Phase 3B; zero new legacy references permitted.]**

## Consequences

- Contributors see the architecture, ADRs (0000–0012), and compatibility rules in Git instead of untracked local docs; the docs gate (ADR 0005–0012 present, tracked docs clean) is part of Phase 2 exit.
- Legacy policy revised by ADR-0012: single-stack hard cutover in Phase 3B (legacy LXSL/`software/src`/old headers/URI aliases/legacy harness paths deleted) without backward-compat shims; no pre-final board test dependency.
- `software/pcie_boot_rom/` remains intact; no accidental breakage of PCIe boot from legacy cleanup.
- Cleanup staged with simulation-based replacement evidence (R1 + R2-SIM) before deletion; Phase 3B rollback requires revert + rerun of R1/R2-SIM.

## Alternatives Considered

- **Continue ignoring `doc/` or rely on manual force-add**: rejected; authoritative architecture docs would remain untracked/fragile for contributors and CI.
- **Delete LXSL stack immediately in Phase 1**: rejected at Phase 1 time; superseded by ADR-0012 Phase 3B hard deletion after Phase 3A contract + R1/R2-SIM.
- **Keep legacy frozen/isolated indefinitely with `--legacy-lxsl`**: rejected by ADR-0012; user approved dropping legacy before end; transitional shims removed in Phase 3B.
- **Move/delete `software/pcie_boot_rom/` together with legacy cleanup**: rejected; it is a production boot path with direct header dependencies (separate ADR required for relocation).

## Verification

- Git check shows `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/PRODUCTION_INVENTORY.md`, `doc/adr/0000`–`0012`, and the execution plan tracked; `.gitignore` has scoped ignore rules and no absolute paths.
- Phase 2 docs gate: `doc/adr/0005-*.md` … `0012-*.md` exist and tracked docs have no unintended deletions; Phase 0 boundary/legacy lint (`python3 tools/check_layers.py`) passes with narrow baseline exceptions; Phase 3B removal gate requires production code/build/tests/docs to have no legacy LXSL/`software/src`/old-alias references and `setup.py`/`software/__init__.py` no packaging of legacy.
- Offline install/import check passes without local machine path dependencies (Phase 8).
- `software/pcie_boot_rom/` still builds with its required headers; migrated harness/production-path simulation (R1/R2-SIM) evidence is recorded before `software/src` removal, and final board verification occurs only in Phase 8 `V-HW-FINAL`.
