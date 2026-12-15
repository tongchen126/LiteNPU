# ADR-0003: Authoritative Documentation Tracking and Legacy LXSL Isolation

- **Date**: 2026-12-16
- **Status**: Accepted
- **Deciders**: Phase 0 software refactor (IMP-ARCH, IMP-BUILD, ORCH)
- **Related**: `doc/ARCHITECTURE.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md`

## Context

`.gitignore` previously ignored `doc/` broadly, so architecture decisions and compatibility notes were not tracked in the open-source repository. Phase 0 added scoped negations (`doc/*` plus explicit unignores for `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/PRODUCTION_INVENTORY.md`, `doc/adr/**`, and `doc/20261216_litenpu_software_refactor_execution_plan.md`); those authoritative docs are unignored in the working tree but are not yet Git-tracked until the Phase 0 commit. The repository also contains two parallel runtime/scheduler stacks: the production `driver/common` path used by Linux and `demo/baremetal/main.c`, and the legacy LXSL stack (`test/baremetal_lxsl/`, `software/src/`, and related client/firmware references in `deploy/`, `bench/`, and `test/harness/`). Some test tiers (`c_sw`, `migen_sim`, `xsim`, `bench/runners`) still depend on `software/src`; `software/pcie_boot_rom/` depends on headers in `software/include/` and is a production PCIe boot path. Deleting legacy immediately would break existing verification and hardware flows before replacement parity exists.

## Decision

### 1. Docs tracking

- Authoritative documentation lives under `doc/` and is tracked in Git: `doc/ARCHITECTURE.md`, `doc/adr/0000-template.md` and accepted ADRs (`doc/adr/0001-*.md` onwards), and future `doc/COMPATIBILITY.md`.
- `.gitignore` now scopes `doc/*` with explicit negations for the authoritative paths above so local scratch or unreviewed dated drafts stay ignored while `doc/ARCHITECTURE.md`, `doc/adr/`, `doc/PRODUCTION_INVENTORY.md`, and `doc/COMPATIBILITY.md` are reachable [current]. These docs are unignored and ready for the Phase 0 commit (not yet Git-tracked until that commit lands); no absolute paths in `.gitignore` or docs.
- Date-stamped reports (`doc/2026*_*.md`) are historical reference/archive material, not normative. New durable decisions (ABI/package, backend registry, ownership, directory moves) require a short ADR under `doc/adr/`. Old reports are archived/indexed under `doc/` [planned: Phase 7].
- All docs, commands, and scripts use repository-relative paths and environment variables only; no absolute filesystem paths.

### 2. Legacy LXSL isolation (frozen, not deleted until replacement parity)

- LXSL legacy components are frozen and isolated from the production build/default documentation before being removed; they are **not deleted** until replacement parity is implemented and verified:
  - `test/baremetal_lxsl/` (including its firmware) moves to `test/legacy_lxsl/` or remains selectable only via an explicit `--legacy-lxsl` switch; production packaging (`software/__init__.py`, `setup.py`) must stop exporting/packaging it [Phase 1].
  - `software/src/` (old scheduler/dispatch/CPU ops/runtime/loader/SW+HW HAL) is marked deprecated [Phase 1], remains available for `c_sw`/`migen_sim`/`xsim`/`bench/runners` until migrated to mock/driver-common or a minimal `test/reference_runtime/` with parity verified, then removed [Phase 4/7].
  - `software/include/`, particularly `litenpu_abi.h` and `litenpu_hal.h`, must not be deleted with legacy cleanup because `software/pcie_boot_rom/` depends on them; header duplication/consolidation with driver/UAPI contracts is handled separately [Phase 2/6].
- **Keep `software/pcie_boot_rom/`**: it is the production PCIe boot path, not legacy. Any future relocation to `firmware/pcie_boot_rom/` requires a separate ADR and reference updates.
- Legacy bring-up backends `driver/backends/backend_linux_uio.c` (`uio://`) and `driver/backends/backend_pcie.c` (`pcie://`) become optional/debug, default off (`LITENPU_ENABLE_LEGACY_BACKENDS` or legacy subdirectory) [Phase 1].
- `deploy/`, `bench/`, and harness references to LXSL scheduler firmware are decoupled with an explicit transitional path; hardware verification must remain usable during cleanup and final hardware acceptance must exercise the refactored production path [Phase 1/6/7].
- Legacy code must not flow back into production builds/sources; `tools/check_layers.py` enforces `production_legacy_lxsl_reference` checks across production source/build files (with narrow Phase 0 baseline exceptions in `tools/architecture_baseline.json` for existing surfaces to be removed/isolated in Phase 1) [current].

## Consequences

- Once the Phase 0 commit lands, contributors see the architecture, ADRs, and compatibility rules in Git instead of untracked local docs (the paths are unignored and ready to add now).
- Production build surface shrinks in Phase 1 while existing test/hardware workflows keep working through an explicit legacy path.
- `software/pcie_boot_rom/` remains intact; no accidental breakage of PCIe boot from legacy cleanup.
- Cleanup is staged and reversible with parity evidence before deletion.

## Alternatives Considered

- **Continue ignoring `doc/` or rely on manual force-add**: rejected; authoritative architecture docs would remain untracked/fragile for contributors and CI.
- **Delete LXSL stack immediately in Phase 1**: rejected; breaks `c_sw`/harness/bench and transitional hardware verification before replacement parity exists.
- **Move/delete `software/pcie_boot_rom/` together with legacy cleanup**: rejected; it is a production boot path with direct header dependencies.

## Verification

- Git check after the Phase 0 commit shows `doc/ARCHITECTURE.md`, `doc/PRODUCTION_INVENTORY.md`, `doc/adr/*.md`, and the execution plan tracked; before that commit they are unignored and ready to stage. `.gitignore` has scoped ignore rules and no absolute paths.
- Phase 0 boundary/legacy lint (`python3 tools/check_layers.py`) passes with narrow baseline exceptions; Phase 1 removal gate requires production code/build references to no LXSL scheduler/`software/src`, and `setup.py`/`software/__init__.py` no longer packaging `test/baremetal_lxsl`.
- Offline install/import check passes without local machine path dependencies.
- `software/pcie_boot_rom/` still builds with its required headers; migrated `c_sw`/harness/bench parity and production hardware verification are recorded before `software/src` removal.
