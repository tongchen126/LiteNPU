# ADR-0011: Canonical Tensor/Layout Contract and Immutable `ExecutionPlan`

- **Date**: 2026-12-16
- **Status**: Accepted
- **Deciders**: Phase 3 software refactor (IMP-ARCH, IMP-COMP, IMP-RT, IMP-TEST, ORCH)
- **Related**: `doc/adr/0010-package-plan-diagnostics-and-abi-versioning.md`, `doc/adr/0012-hard-legacy-removal-and-single-package-abi.md`, `compiler/lowering.py`, `compiler/lowering_passes.py`, `compiler/emulator.py`, `driver/common/litenpu_runner.c`, `driver/common/litenpu_cpu_fallback.c`, `doc/20261216_litenpu_software_refactor_execution_plan.md` (§1.3.11, §1.3.12, §1.3.14, A-17..A-24, Phase 3A/4/5)

## Context

Today compiler lowering, runtime runner, CPU fallback, and session IO each interpret layout/stride/tail/padding/prepack/quantization flags (`STRIDED_*`, `PAD64_*`, `TILE_BLOCKED_*`, IO layout/prepack) in scattered code. `driver/common/litenpu_runner.c`, `litenpu_cpu_fallback.c`, and `litenpu_session.c` all contain layout/stride/tail logic (baseline: 7/8 modules contain such logic; `litenpu_runner.c` 5996 lines). Runtime "lowering" of plan semantics to `HWTileDesc` would keep model/op/layout semantics in the runtime, contradicting the backend transport-only contract (ADR-0006). Compiler and runtime also need a shared canonical tensor/layout vocabulary so CPU fallback, host/mock runtime, compiler/emulator parity tests, and diagnostics agree.

The plan additionally requires device-side overlap without dynamic scheduling: features like double-buffering/prefetch and MF-16/17/22 benefits are inexpressible in a flat serial step list. Accepted A-17/A-18/A-20/A-21/A-22/A-23/A-24 decisions define relocation, single-plan cardinality, static partial order with conflict closure, tile-level plan with HW geometry fingerprint, closed step kinds/locatability, `access[]`-derived hazards, and declarative tile pipelines.

Phase 3A freezes this contract and delivers headers/schemas/skeleton/property/negative tests + R1 vertical slice; Phase 4 implements compiler emission + v6 loader; Phase 5 implements runtime validator/executor + pure layout primitives.

## Decision

### 1. Canonical tensor/layout/quant contract (ADR-0011, §1.3.11)

All tensors in an `ExecutionPlan` are described by canonical `lp_tensor_desc_t` records, never by scattered runtime flag interpretation:

```c
/* Field set frozen (C type names/widths finalized in Phase 3A internal header) */
lp_tensor_desc_t {
    dev_addr / offset representation for bound address (patched via reloc);
    dims[];                 /* logical tensor dimensions */
    elem_strides[];         /* element strides */
    byte_strides[];         /* byte strides */
    row_stride_bytes;
    offset_bytes;
    valid_m, valid_n, valid_k; /* valid extents/tails (e.g. M/N/K tails) */
    dtype;
    layout_kind;            /* closed lp_layout_kind_t */
    quant_desc;             /* lp_quant_desc_t */
    flags;
    memory spans[];         /* explicit buffer/span ranges for access analysis */
}
```

- `lp_layout_kind_t` is **closed**: `RAW`, `PADDED_ROW`, `TILED_BLOCKED`, `ONCHIP`. Adding a kind is an ADR revision, never a silent enum addition.
- `lp_quant_desc_t` freezes scale/zero-point/quantization mode fields (including W4 group quant metadata reference) used by plan/layout/quant section and emulator/runtime parity; format details are fixed in Phase 3A schema.
- Explicit memory spans describe allocation/access extents; aliases/subviews are modeled in the memory/arena/BO table and plan spans so overlap/hazard analysis can see true ranges.
- Runtime must not combine/interpret `STRIDED_*`/`PAD64_*`/`TILE_BLOCKED_*`/IO layout/prepack booleans. Those legacy flags are compiler input/decisions normalized by `layout_normalize` into canonical descriptors + explicit transforms; runtime executes descriptors only.

### 2. Immutable compiler-emitted `ExecutionPlan` (§1.3.12)

Package v6 contains exactly one immutable `ExecutionPlan` (see §3). The plan contains:

- `tensors[]` — canonical tensor descriptors with `source_op_index:u16` and optional name reference into package `NAMES` section (A-22);
- ordered `steps[]` — each step with `lp_step_kind_t`, `engine_id`, `waits_on[]`, `access[]`, optional `tile_loop`, `source_op_index`/name reference, and kind-specific payload;
- explicit layout transform operations (no runtime-implied bias/quant/layout conversions);
- memory/arena/BO/lifetime plan (buffer slots, sizes, alignment, owner/refcount/in-flight rules; model load admission per ADR-0008);
- diagnostics/plan statistics (tensor/step/tile/descriptor/reloc counts, overlap/tile pipeline metrics).

#### Closed `lp_step_kind_t` (A-22)

The enum is a closed set: `COMPUTE_HW`, `COMPUTE_CPU`, `COPY_STRIDED`, `PAD_TAIL`, `TRANSPOSE`, `COMPACT_ROWS`, `QUANTIZE`, `DEQUANTIZE`, `SYNC_RANGE`. The word "etc." is removed from the contract: Phase 3A freezes this list; adding a step kind during Phase 4/5/6/7 is a phase acceptance failure unless an ADR revision explicitly records it. Every operator in `test/model_matrix` must be expressible as a sequence of existing step kinds, evidenced by the step-kind coverage matrix test (`test_step_kind_coverage.py`, §5.8). Plan validator rejects any unknown step kind with `LITENPU_ERR_BAD_PLAN`; it **must not** skip an unknown step and continue.

#### Compiler/runtime division

- Compiler `layout_normalize` pass + plan builder freezes all layout/stride/tail/padding/prepack/quant decisions, tile partition, memory/arena/BO plan, step order/engine/waits/access/tile-loop, and emits descriptor templates + reloc + v6 package. No runtime geometry/layout derivation or semantic lowering.
- Runtime loads/validates/executes frozen plan mechanically; no tile count/tail/stride/padding computation from model geometry; no dynamic dependency construction/scheduling; no implicit merging/splitting/reordering of steps; no "for safety run fully serial" fallback (test-only explicit compile switch allowed only when documented in report).
- Compiler and runtime share pure layout primitives module contract, but **emulator independence**: `compiler/emulator.py` (numpy oracle) and frozen golden corpus under `test/golden/` must not import/reuse Phase 5 `driver/common/layout/` primitives or cmd/descriptor emitter; golden expected values are generated once by numpy oracle and re-frozen only via explicit PR/review (`test_oracle_independence.py`, `test_golden_corpus.py`, Phase 3A per A-05).

### 3. Package ↔ plan cardinality and locatability (A-18, A-22)

- v6 package contains **exactly one** `ExecutionPlan`. Loader validates plan cardinality after section directory parse and before payload semantic use: `0` or `>1` plan sections -> deterministic `LITENPU_ERR_PLAN_COUNT`. Plan `tensors[].dims` must match package tensor descriptors; inconsistency -> `LITENPU_ERR_BAD_PACKAGE`.
- Shape/batch changes require recompiling/replacing the package. Future shape buckets are **not** multiple plans in one section; if ever needed, a new section id `PLAN_DIRECTORY` (`shape_signature -> plan_section_offset`) plus a shape-selection parameter on `litenpu_model_create_context()` will be introduced. v6 reserves section id ranges for `PLAN_DIRECTORY` but does **not** implement it; undeclared plan sections are rejected.
- Every tensor/step carries `source_op_index:u16` and optional name reference into `NAMES` section; runtime errors can report layer/step/tile (`source_op_index` + name + step index) without layout/semantic guessing. `source_op_index`/`NAMES` schema is frozen in Phase 3A (field addition later would change section layout).
- Model load device memory admission (A-22c, ADR-0008): plan memory plan gives resident requirements; load fails deterministically with OOM-class error + required/available numbers if device capacity is insufficient.
- Test names: `test/test_plan_cardinality.py` (0/2/corrupt directory reject + error code), `litenpu_model_num_inputs/outputs` read from plan; `--strict-hw` unsupported shape/batch yields deterministic diagnostic (no silent CPU downgrade).

### 4. Relocation contract: address-free templates + `lp_reloc_t` (A-17)

- Compiler emits **address-free** `HWTileDesc` templates (address fields placeholders) + relocation table `lp_reloc_t`:
  `{ template_byte_offset:u32, bo_slot:u16, bo_byte_offset:u32, width:u8 ∈ {32,64}, kind:u8 ∈ {ABS_BASE, BASE_PLUS_OFFSET}, flags }`.
- `bo_slot` indexes the plan BO/arena table (same slot numbering space as `step.access[].buffer_slot`, A-23). Templates and relocation tables are v6 package sections covered by CRC/hash/bounds/overlap validation.
- Runtime responsibilities:
  - **load**: parse reloc entries into `(template_offset, bo_handle, offset)`, validate `bo_slot` in range, width valid, target byte range within owning template (tile boundary per A-21: each reloc belongs to a tile template and must stay inside that tile's template range); dangling/missing/duplicate/out-of-bounds reloc -> `LITENPU_ERR_BAD_PACKAGE`; validate all relocs resolved before execution.
  - **submit**: patch current BO base address into template copies according to kind/offset, then fire descriptor/CommandRing; runtime never recomputes stride/tail/descriptor fields from tensors/steps.
- Emitter/template/reloc generation belongs to compiler codegen (`IMP-COMP`, Phase 4); reloc applier/load validation belongs to runtime (`IMP-RT`, Phase 4 loader / Phase 5 executor). Phase 3A freezes `litenpu_reloc.h`/schema fields, validation rules/error codes, and `test_reloc_contract.py` skeleton; Phase 4 implements compiler emitter + loader; Phase 5 implements static/heap/mock reloc application.
- Address independence requirement: same package patched with two different BO base addresses yields bit-identical execution results; patched descriptor bytes match emulator reference descriptor bytes; negative cases all cleanly reject. Reloc entry count and template byte size are reported in plan budget/metrics (A-06/A-17).

### 5. Step concurrency, conflict-derived dependencies, and `tile_loop` (A-20/A-23/A-24)

#### `engine_id` and `waits_on[]`

- `lp_step_t.engine_id:u8` is a closed enum: `TILE`, `DMA2D`, `NORM_REDUCE`, `POINTWISE`, `TRANSPOSE`, `CPU`, `SYNC`. It expresses **resource exclusivity** only: two steps with the same `engine_id` must not be simultaneously active. It does **not** by itself grant or deny overlap.
- `waits_on[]` is a static list of preceding step indices this step depends on. Array order of `steps[]` = submission order. `waits_on` entries may reference only **prior** indices, must be acyclic, and referenced steps must exist; violations return `LITENPU_ERR_BAD_PLAN` at validation. Default missing/empty `waits_on` means depends on the previous step (conservative serial), not "arbitrary parallel" (§2 constraint 14). Executor dispatches by static partial order derived from `waits_on`; no runtime dynamic scheduling.
- **Conflict-derived dependency (A-23, correcting A-20)**: overlap permission is determined solely by memory range conflict, not engine exclusion. Each `lp_step_t` carries `access[]`: `{ buffer_slot:u16, byte_offset:u32, byte_len:u32, mode:u8 ∈ {READ, WRITE, RW} }`; `buffer_slot` uses the same numbering space as reloc `bo_slot`.
  - Compiler derives `waits_on` by arena interval conflict analysis covering RAW/WAR/WAW hazards and writes them into the plan. Any pair of steps allowed to overlap must have pairwise-disjoint `access[]` ranges.
  - Validator independently re-checks the conflict closure: for any step pair `(i, j)` where `j` is not in `i`'s transitive dependency closure and both may overlap, their `access` intervals must not intersect (including READ/RW and RW/RW cases). Violations return `LITENPU_ERR_BAD_PLAN` and report the conflicting `buffer_slot` and byte interval. Validation is static, deterministic, load-time (interval sorting or `O(n^2)` acceptable; plan size bounded).
  - Forbidden: writing `waits_on` without `access[]`; runtime adding "safety waits" (breaks overlap target and hides compiler defects). `engine_id` mismatch/equality checks are resource constraints layered on top of conflict closure.
- Tests (`test/test_plan_schedule.py`): (a) same plan forced serial vs partial-order dispatch yields bit-identical results; (b) invalid `waits_on` (forward/cycle/out-of-range/missing reference) cleanly rejected; (c) overlap ratio structural metric; (d) WAW/WAR conflict without `waits_on` rejected reporting `buffer_slot`; (e) property test: validator rejects iff real hazard exists (no false positives/negatives); (f) reverse proof: clearing all `waits_on` on a real model plan must be rejected (proves dependencies are derived, not hardcoded serial).

#### Declarative `tile_loop` (A-24)

- `kind = COMPUTE_HW` steps may carry `tile_loop { tile_count:u32, pipe_depth:u8, stages[] }`; `stages[]` ordered items `{ engine_id:u8, lag:u8, access[] }`; `lag` means stage operates on tile `i - lag` (`0` = current tile, `1` = previous tile). `pipe_depth = 0` means not pipelined (per-tile serial, equivalent to current semantics); typical value 2.
- `tile_loop` is **declarative** and never expanded into `steps[]` (expansion is `tile_count × |stages|` entries, unacceptable package/memory size). Validator statically analyzes one iteration with depth `K`: stage conflict/order and depth compatibility; `pipe_depth` incompatible with available tile workspace buffer copies is rejected (`LITENPU_ERR_BAD_PLAN` / bounds error as frozen schema). `pipe_depth` determines tile workspace requirement (`≈ K × tile size`) and is included in static pool formulas/A-06 budget.
- Compiler chooses `pipe_depth` and stage structure; runtime mechanically rotates fixed stages by `pipe_depth`/`lag`, never chooses prefetch depth, never reorders stages, never reschedules across tiles. Tests (`test/test_tile_pipeline.py`): numeric bit-equality for `pipe_depth ∈ {0,1,2}` (depth affects performance only), incompatible depth/buffer-copy rejection; §5.7 reports step-level and tile-level overlap separately.

### 6. Tile-level plan and HW geometry fingerprint (A-21)

- `ExecutionPlan` is **tile-level**: tile partitioning is performed and frozen by compiler using target bitstream geometry (`TILE_M/N/K`, `SIMD_K`, `LANES_N`, `DMA_BUS_WIDTH`, `ONCHIP_ARENA_BYTES`). Each `COMPUTE_HW` step carries its tile descriptor template(s) and reloc ranges per tile. Runtime only patches/fires/validates; it must not compute `ceil(M/TILE_M)` tile counts, tails, strides, or padding. (This resolves the contradiction between "runtime no geometry derivation" and "runtime emitter lowers to `HWTileDesc`"; emitter moves to compiler Phase 4, runtime applies reloc only.)
- v6 package header carries `hw_geometry` fingerprint substructure: explicit fields `TILE_M`, `TILE_N`, `TILE_K`, `SIMD_K`, `LANES_N`, `DMA_BUS_WIDTH`, `ONCHIP_ARENA_BYTES` plus a covering hash over these fields. At load, runtime compares each field against CSR-measured device values; any mismatch returns `LITENPU_ERR_HW_CAPS_MISMATCH` with expected-vs-measured diagnostic line. `required_features` check remains independent and parallel: both must pass. Under `--strict-hw`, mismatch is never downgraded to warning. `test_hw_geometry_fingerprint.py` supplies same-`feature_mask` / different-`TILE_M`/`SIMD_K` negative fixtures and asserts field-by-field rejection.
- Package/plan byte budget and static pool worst-case formulas must account for tile-level template/reloc entries (64B/tile template + reloc entries; `bert_base` measured and upper bound filled per A-06).

### 7. Pure layout primitives, `session_io`, and dispatch rules

- Pure layout primitives module (`driver/common/layout/` or equivalent internal module, shared `IMP-RT`/`IMP-COMP` contract) exposes typed, deterministic, side-effect-free C APIs: `copy_strided`, `pad_tail`, `transpose`, `compact_rows`, `quantize`/`dequantize`, `im2col`/`pad`. Used by CPU fallback, host/mock runtime, and compiler/emulator parity tests; no global state, no OS/backend dependencies, no dynamic hooks. Operator math and layout handling are separated.
- `session_io` (and future context IO binding) is the **only** user tensor ↔ canonical descriptor boundary: FP32 quant/dequant, layout transpose, padding/compacting, prepack handling are normalized here or by compiler-frozen transforms; no ad-hoc layout handling in runner/backends/adapters.
- **Dynamic hook/callback prohibition**: no dynamic hook/callback dispatch for layout/stride/tail/quant/operator dispatch; only closed enums and static const tables compiled known at build time. Existing versioned `litenpu_backend_ops_t` remains only transport boundary (ADR-0006).
- Boundary lint (Phase 3A) enforces layout/stride/tail logic only in approved module(s), no dynamic hook/callback, no legacy refs, no `software/src` compilation; `driver/common/layout/` import direction checked so oracle/emulator never imports it (A-05).

### 8. Current status and staging

- **Frozen now (Phase 3A contract)** / **Phase 2 existing code**: Phase 2 has compiler contract modules `geometry.py`, `capabilities.py`, `diagnostics.py` and internal header split; no `lp_tensor_desc_t`/plan/reloc/layout modules or v6 package exist yet. Phase 3A delivers internal headers (`litenpu_plan.h`/`litenpu_layout.h`/`litenpu_reloc.h` or unified schema as frozen), schema/validator skeleton, pure layout primitives API skeleton and C tests, property/negative contract tests listed above, boundary lint, R1 minimal vertical slice (compile a GEMM model → v6-only package → plan validator → mock/host runtime execution → numpy emulator 0-ULP; no `software/src`, no runtime layout reuse by oracle). Phase 4 implements compiler pass pipeline/layout_normalize/plan builder/emitter/reloc/v6 package + loader validation; Phase 5 implements runtime validator/executor, pure layout ops, context/workspace, tile pipeline rotation, conflict closure check; Phase 6 adapters use canonical layout/session_io path; no RTL changes.
- **Error codes**: `LITENPU_ERR_BAD_PACKAGE`/`LITENPU_ERR_BAD_PLAN`/`LITENPU_ERR_PLAN_COUNT`/`LITENPU_ERR_BAD_ABI`/`LITENPU_ERR_BOUNDS`/`LITENPU_ERR_CRC_MISMATCH`/`LITENPU_ERR_HW_CAPS_MISMATCH`; exact numeric assignments frozen in Phase 3A without renaming existing public codes. Model load OOM subclass per ADR-0008.

## Consequences

- Compiler owns all layout/tiling/fusion/dependency semantics; runtime becomes a deterministic plan validator/executor and transport caller, eliminating duplicated layout logic and enabling cross-language parity.
- Device-side overlap is expressible statically and safely: compiler derives `waits_on` from `access[]` conflicts; validator independently rechecks; runtime never dynamically schedules or silently serializes.
- Tile-level plan + HW geometry fingerprint prevents silent wrong results when bitstream geometry changes without recompiling; reloc decouples package from device addresses (same package reusable across processes/devices/BO bases).
- Single-plan v6 package and closed step kinds stabilize package/section layout and make plan budget/diagnostics predictable.
- Phase 3A/4/5 add substantial schema/validator/emitter/executor code; Phase 3B deletion of `software/src` matches R1 vertical slice requirement; old runtime removal proceeds without compat shims; no RTL changes.

## Alternatives Considered

- **Runtime lower steps to `HWTileDesc` from tensors**: rejected; would require runtime tile/stride/tail/geometry derivation and keep model/layout semantics in runtime, contradicting ADR-0006/§1.1.4 and A-21 tile-level plan.
- **Flat serial step list with only `SYNC_RANGE`**: rejected; cannot express DMA/compute overlap or tile-loop double buffering required by MF-16/17/22 performance targets (§5.7); static partial order + declarative tile loop solves without dynamic scheduling/JIT.
- **Engine non-conflict as overlap permission (original A-20 rule)**: rejected; engine exclusivity does not address RAW/WAR/WAW memory hazards; A-23 access interval conflict closure + independent validator check is the correct safety condition.
- **Expand tile loop stages into steps[]**: rejected; package/plan size scales as `tile_count × |stages|`; declarative `tile_loop` with one-iteration/depth-K validation keeps size bounded.
- **Allow dynamic hooks/callbacks for layout/op dispatch**: rejected; non-deterministic, untestable across Python/C/bare-metal, and conflicts with closed enum/static table discipline.
- **Share runtime layout primitives with emulator/compiler golden generation**: rejected by A-05; shared implementation would mask common-mode bugs, so oracle remains independent numpy implementation with frozen golden corpus.

## Verification

- Phase 3A: layout algebra Python/C/emulator parity property tests; plan schema/validation tests; `test_reloc_contract.py` (address independence, byte-identical patched descriptors, out-of-range/duplicate/missing reject); `test_plan_cardinality.py`; `test_plan_schedule.py` + `PlanHazardTest` (serial/parallel bit equality, invalid waits, conflict negative, property/reverse proof); `test_tile_pipeline.py` (`pipe_depth ∈ {0,1,2}` bit equality, incompatible depth/buffer reject); `test_hw_geometry_fingerprint.py`; step-kind coverage matrix; `test_oracle_independence.py`; `test_golden_corpus.py`; R1 0-ULP; boundary lint; plan budget `tools/plan_budget.py`.
- Phase 4: compiler emits v6-only plans/relocs/templates/NAMES/hw_geometry; loader accepts only v6, rejects v4/v5 cleanly; `test_plan_schedule.py` passes on real model; coverage matrix green on `resnet18`/`mobilenetv3_small`/`bert_base`/`vit_b16`/`yolov8n_w4`; model-load OOM admission tests; reloc/tile/cardinality negative tests end-to-end; no v4/v5 accept fixtures.
- Phase 5: runtime validator/executor/pure layout ops/session_io boundary complete; conflict closure independent implementation matches compiler; tile pipeline rotation; context concurrency/workspace tests; layout logic only in approved module; `litenpu_runner.c` split metrics vs §5.7; `V-STATIC-P5`/`V-SIM-P5` green.
- Phase 8: final static/sim/hardware verification (board-level only at `V-HW-FINAL`) confirms no legacy/v4-v5 paths, geometry fingerprint/reloc/tile pipeline 0-ULP, and no RTL/TileEngine/CommandRing/CSR modifications.

## References

- `compiler/emulator.py`, `compiler/lowering.py`, `compiler/lowering_passes.py`, `compiler/onnx_frontend/context.py`, `compiler/packer.py`
- `driver/common/litenpu_runner.c`, `driver/common/litenpu_cpu_fallback.c`, `driver/common/litenpu_session.c`
- `driver/include/internal/litenpu_backend.h`, `driver/include/internal/litenpu_hw_regs.h`, `driver/include/internal/litenpu_package.h`
- `doc/adr/0001-rtl-freeze-boundary.md`, `doc/adr/0006-backend-ops-contract-and-registry.md`, `doc/adr/0008-allocator-bo-and-range-sync.md`, `doc/adr/0010-package-plan-diagnostics-and-abi-versioning.md`, `doc/adr/0012-hard-legacy-removal-and-single-package-abi.md`
- `doc/20261216_litenpu_software_refactor_execution_plan.md` §1.3.11, §1.3.12, §1.3.14, A-17..A-24, §5.7/5.8
