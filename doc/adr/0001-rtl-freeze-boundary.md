# ADR-0001: RTL Freeze Boundary During the Software Refactor

- **Date**: 2026-12-16
- **Status**: Accepted
- **Deciders**: Phase 0 software refactor (IMP-ARCH, ORCH)
- **Related**: `doc/ARCHITECTURE.md`, `doc/20261215_litenpu_software_refactor_plan.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md`

## Context

The software stack refactor moves runtime/compiler/kernel/backend boundaries, headers, and build profiles. Hardware behavior, descriptor formats, and CSR maps are already deployed to model-independent bitstreams and hardware verification flows. Changing RTL or hardware layout during software restructuring would mix concerns, invalidate existing bitstream/package compatibility tests, and make 0-ULP regressions harder to isolate. Some known bottlenecks have RTL-side enablers (MF-04/05/06/08/09/10/12/13), but they are not part of this refactor.

## Decision

During the software refactor, the following hardware surfaces are **frozen**:

- `core/` gateware, including TileEngine engines and all sub-engines (`core/engine.py`, `core/pe.py`, `core/accum.py`, `core/epilogue.py`, `core/buffers.py`, `core/zp_comp.py`, `core/unpack.py`, `core/pointwise.py`, `core/dma_ops.py`, `core/spatial2d.py`, `core/transpose.py`, `core/norm_reduce.py`, `core/subengine.py`);
- TileEngine descriptor execution layout and `core/cmd_ring.py` CommandRing descriptor/dispatch semantics;
- `core/csr_defs.py` and the CSR address/field layout exposed through generated `csr.csv` and consumed by software (`driver/include/internal/litenpu_hw_regs.h`);
- `soc/integration.py` and LiteNPUCore integration.

Any change touching these files or contracts is rejected by normal review/verification unless the **user explicitly approves** the change. An approved RTL change must be a separate, isolated PR and must include:

1. a single-sample directed `xsim` verification record; and
2. a hardware verification record on a supported board (volatile `--load`, documented bitstream/hw_manifest/model/shape), plus compatibility review for existing packages and bitstreams.

Software work related to RTL+software items (`MF-04/05/06/08/09/10/12/13`) is limited to diagnostics, metadata, capability/constraint expression, compiler-side rejection/planning, and handoff documentation. Software must continue to treat the descriptor/CSR/CommandRing contract as an external versioned contract (HW ABI v3) and must not compensate by changing RTL during this refactor.

## Consequences

- Software refactor phases preserve existing bitstream compatibility and avoid re-verification of frozen RTL.
- Known RTL enablers are deferred to a separately planned phase and gated by `HWFeature`/capability checks and compatibility tests.
- Software contract tests and headers may evolve, but must not silently alter assumptions about the frozen CSR/descriptor layout; software-side diagnostics must surface unsupported boundary cases at compile/load time instead of modifying RTL.
- A user-approved RTL change resets the freeze assumption only for that isolated change and requires fresh xsim and hardware evidence.

## Alternatives Considered

- **Allow small RTL fixes opportunistically**: rejected because it breaks verification independence, mixes hardware/software risk, and invalidates the frozen boundary baseline.
- **Freeze only externally visible CSR but allow internal core edits**: rejected because TileEngine/CommandRing behavior and timing are part of the 0-ULP/hardware contract; even internal edits require re-verification.

## Verification

- Static review/diff confirms no modifications to frozen paths (`core/`, `soc/integration.py`) during refactor PRs, except an explicit user-approved PR.
- Software/compiler tests reject unsupported geometries/capabilities at compile/load time (no silent runtime geometry guessing).
- Existing emulator/C software/single-sample xsim/hardware 0-ULP and compatibility tests remain green.
- Any approved RTL change includes documented single-sample xsim and hardware verification evidence.
