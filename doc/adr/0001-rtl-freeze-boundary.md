# ADR-0001: RTL Freeze Boundary During the Software Refactor

- **Date**: 2026-12-16
- **Status**: Accepted
- **Deciders**: Phase 0 software refactor (IMP-ARCH, ORCH)
- **Related**: `doc/ARCHITECTURE.md`, `doc/20261215_litenpu_software_refactor_plan.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md`, `doc/adr/0014-minimal-rtl-enabler-program.md` (limited authorized exception for HW-1/HW-2/HW-3)
- **Clean-build note (2026-12-16, E-09)**: Per the user's clean-build directive, compiler/runtime/kernel/adapters/firmware/bitstream are built together from the current tree; there is no backward-compatibility obligation for pre-refactor software, package ABI v4/v5, old bitstreams, old encodings/descriptors, old URIs, or legacy paths. Old versions/unsupported features are deterministically rejected (`LITENPU_ERR_BAD_ABI`, `LITENPU_ERR_HW_CAPS_MISMATCH`, etc.). `feature_mask`/`required_features`/`hw_geometry` only guarantee current bitstream↔current package pairing and current-build feature selection/contract gating, not old compatibility.

## Context

The software stack refactor moves runtime/compiler/kernel/backend boundaries, headers, and build profiles. Hardware behavior, descriptor formats, and CSR maps are built and verified together with the current-tree software under the clean-build policy (no old bitstream/package compatibility obligation). Changing RTL or hardware layout during software restructuring would mix concerns, invalidate current clean-build bitstream/package pairing and 0-ULP regression evidence, and make failures harder to isolate. Some known bottlenecks have RTL-side enablers (MF-04/05/06/08/09/10/12/13). They are not part of the software phases; the user has approved only a bounded, separately staged exception for the minimal RTL enablers HW-1/HW-2/HW-3 as defined in `doc/adr/0014-minimal-rtl-enabler-program.md` (MF-04 and broad multi-engine/async scheduler RTL remain outside this refactor).

## Decision

During the software refactor, the following hardware surfaces are **frozen**:

- `core/` gateware, including TileEngine engines and all sub-engines (`core/engine.py`, `core/pe.py`, `core/accum.py`, `core/epilogue.py`, `core/buffers.py`, `core/zp_comp.py`, `core/unpack.py`, `core/pointwise.py`, `core/dma_ops.py`, `core/spatial2d.py`, `core/transpose.py`, `core/norm_reduce.py`, `core/subengine.py`);
- TileEngine descriptor execution layout and `core/cmd_ring.py` CommandRing descriptor/dispatch semantics;
- `core/csr_defs.py` and the CSR address/field layout exposed through generated `csr.csv` and consumed by software (`driver/include/internal/litenpu_hw_regs.h`);
- `soc/integration.py` and LiteNPUCore integration.

Any change touching these files or contracts is rejected by normal review/verification unless the **user explicitly approves** the change. An approved RTL change must be a separate, isolated PR (or otherwise independent, revertible commit series explicitly scoped by ADR-0014) and must include:

1. a single-sample directed `xsim` verification record; and
2. a hardware verification record on a supported board (volatile `--load`, documented bitstream/hw_manifest/model/shape), plus current clean-build bitstream/package pairing verification (`feature_mask`/`required_features`/`hw_geometry` mismatch deterministic reject); no pre-refactor package/bitstream compatibility review or obligation. For the ADR-0014 Phase H1/H2/H3 exception, the single-sample directed `xsim` record is required at `V-SIM-Hn`, while the board verification record is deferred to Phase 8 `V-HW-FINAL` per E-01 (no board testing before Phase 8).

Software work related to RTL+software items (`MF-04/05/06/08/09/10/12/13`) is limited to diagnostics, metadata, capability/constraint expression, compiler-side rejection/planning, and handoff documentation, **except** for the user-approved, ADR-0014-scoped Phase H1/H2/H3 minimal RTL enablers (HW-1: MF-05/06/08; HW-2: MF-09/10/12; HW-3: MF-13). Software must continue to treat the descriptor/CSR/CommandRing contract as an external versioned contract (HW ABI v3) and must not compensate by changing RTL during this refactor outside that exception; within ADR-0014 H phases, Hn-DR-frozen current-generation 64B `HWTileDesc` bits/encoding may be allocated/changed without preserving old reserved-bit semantics or old bitstream behavior.

### Authorized limited exception: ADR-0014 minimal RTL enablers (HW-1/HW-2/HW-3)

`doc/adr/0014-minimal-rtl-enabler-program.md` defines the **only** authorized exception to this freeze. It is **not** a blanket removal of the RTL freeze. The exception is limited to:

- the minimal RTL enabler phases **Phase H1, Phase H2, Phase H3** in `doc/20261216_litenpu_software_refactor_execution_plan.md`, executed after Phase 7 software stabilization and before Phase 8 final verification, with independent commits and per-phase design/capability freeze before RTL edits;
- the exact HW-1/HW-2/HW-3 surfaces, target modules, and descriptor/compiler/runtime boundaries listed in ADR-0014 (including current-generation 64B `HWTileDesc` bits/encoding and/or versioned capability contract explicitly frozen at Hn-DR via spec/generator, without preserving old reserved-bit semantics or old bitstream behavior);
- capability signaling through the single-source spec/generator path (`spec/capability_geometry.json` / `spec/plan_contract.json` + `tools/gen_contracts.py`, generated compiler/C/UAPI artifacts, `HWFeature`/`feature_mask` capability reporting, package `required_features`/`hw_geometry` checks) for current clean-build bitstream↔current package pairing and current-tree feature selection/contract gating; mismatches/unsupported features are deterministically rejected (`LITENPU_ERR_HW_CAPS_MISMATCH` etc.), and a capability absent on a current bitstream yields a deterministic compile/load diagnostic or explicit CPU fallback (no legacy encoding fallback, no old-bitstream/old-package compatibility obligation);
- directed single-sample `xsim` verification for each H phase (`V-SIM-Hn`) plus independent `V-STATIC-Hn` scope/contract verification; and
- hardware/board verification only in **Phase 8 `V-HW-FINAL`** (no board tests in H1-H3 or anywhere before Phase 8; missing board/tooling is `BLOCKED`, never PASS).

All other `core/`, `soc/integration.py`, descriptor/CommandRing/CSR/IRQ/DMA semantic changes remain frozen and rejected unless the user explicitly approves a separate isolated change. **No multi-engine, multi-queue, per-step barrier, shadow-CSR, async scheduler, or cross-tile/cross-step double-buffering RTL is authorized** by this exception. Software phases before Phase 8 remain frozen unless scoped by an ADR; software changes for HW-1/HW-2/HW-3 are limited to capability/diagnostics/planner/runtime/plan-descriptor support and deterministic diagnostics or explicit CPU fallback required by ADR-0014 during H1-H3 (no legacy encoding fallback; not during earlier software phases).

## Consequences

- Software refactor phases use clean-build current-tree bitstream/package pairing and avoid re-verification of frozen RTL; no backward compatibility with pre-refactor bitstreams/packages is required (deterministic reject on old/unsupported versions or mismatches).
- Known RTL enablers are deferred to ADR-0014 Phase H1/H2/H3 (after Phase 7, before Phase 8) and gated by `HWFeature`/current-generation capability checks, single-source spec updates, and current bitstream/package pairing positive + mismatch/unsupported-feature deterministic-reject tests (no old bitstream/old package compatibility tests); all non-HW-1/2/3 RTL enablers (including MF-04 and broad async/multi-engine overlap RTL) remain out of scope and require separate user approval/ADR.
- Software contract tests and headers may evolve, but must not silently alter assumptions about the frozen CSR/descriptor layout outside Hn-DR-frozen current-generation descriptor changes; software-side diagnostics must surface unsupported boundary cases at compile/load time instead of modifying RTL.
- A user-approved RTL change resets the freeze assumption only for that isolated change and requires fresh xsim and hardware evidence; rollback = revert current-tree commits and clean rebuild (no promise old bitstreams/packages still run). For ADR-0014 H phases, the hardware/board evidence is consolidated in Phase 8 `V-HW-FINAL` per E-01 rather than testing boards before Phase 8.

## Alternatives Considered

- **Allow small RTL fixes opportunistically**: rejected because it breaks verification independence, mixes hardware/software risk, and invalidates the frozen boundary baseline.
- **Freeze only externally visible CSR but allow internal core edits**: rejected because TileEngine/CommandRing behavior and timing are part of the 0-ULP/hardware contract; even internal edits require re-verification.
- **Treat user acceptance of the scheduler/overlap audit as removal of the RTL freeze**: rejected; acceptance corrects software/plan gates for ABI v3, while ADR-0014 authorizes only the bounded HW-1/HW-2/HW-3 minimal enabler program (no multi-engine/async scheduler RTL). Broader RTL changes still require separate explicit approval and ADR.

## Verification

- Static review/diff confirms no modifications to frozen paths (`core/`, `soc/integration.py`) during refactor PRs, except an explicit user-approved PR or the ADR-0014-scoped Phase H1/H2/H3 changes (checked by `V-STATIC-Hn` for exact scope).
- Software/compiler tests reject unsupported geometries/capabilities at compile/load time (no silent runtime geometry guessing).
- Current-tree emulator/C software/single-sample xsim/hardware 0-ULP tests remain green; current clean-build bitstream↔package pairing tests (`feature_mask`/`required_features`/`hw_geometry`) and old-version/mismatch deterministic-reject negative tests remain green; ADR-0014 H phases require current feature-enabled positive + feature-missing/mismatched pairing deterministic-reject negative tests (no old bitstream/old package compatibility tests, no legacy encoding fallback).
- Any approved RTL change includes documented single-sample xsim and hardware verification evidence; ADR-0014 H phases include single-sample xsim in `V-SIM-Hn` and consolidate production-path board verification in Phase 8 `V-HW-FINAL` (no board testing before Phase 8).
