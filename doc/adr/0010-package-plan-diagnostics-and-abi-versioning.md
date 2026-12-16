# ADR-0010: Package/Plan/Diagnostics Schemas and Independent ABI Version Matrix

- **Date**: 2026-12-16
- **Status**: Accepted; clause-level revisions recorded by ADR-0011 (ExecutionPlan/tensor layout/quant) and ADR-0012 (v6-only hard removal; URI/legacy policy). Package v4/v5 acceptance-removal staging clarified by execution clarification E-02.
- **Deciders**: Phase 2 software refactor (IMP-ARCH, IMP-COMP, IMP-RT, IMP-TEST, ORCH)
- **Related**: `common.py`, `compiler/{geometry,capabilities,diagnostics}.py`, `compiler/packer.py`, `driver/include/internal/litenpu_package.h`, `driver/include/internal/litenpu_hw_regs.h`, `software/include/litenpu_abi.h`, `doc/adr/0011-tensor-layout-execution-plan-contract.md`, `doc/adr/0012-hard-legacy-removal-and-single-package-abi.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md` (§1.3.7, §1.3.8, A-03, A-18, A-21, A-22, Phase 2/3A/4/5)

## Context

LiteNPU has several independently versioned contracts (public C API, package binary ABI, hardware ABI/CSR, kernel UAPI, backend vtable, compiler diagnostics) and previously maintained overlapping constants/schemas in `common.py`, C headers in `driver/include/internal/`, `software/include/litenpu_abi.h`, and UAPI headers. The refactor requires:

- a single machine-readable capability/geometry source of truth (A-03) rather than duplicated literals;
- a clear compiler/runtime responsibility split where compiler emits canonical tensor/layout/quantization and immutable `ExecutionPlan` into a package (ADR-0011), and runtime only loads/validates/executes;
- package ABI **single-version v6-only** target with versioned section directory/TLV; old v4/v5 packages cleanly rejected with deterministic errors, no old reader/fallback/accept fixtures (ADR-0012);
- a deterministic, versioned `CompileDiagnostics` schema whose serialized form contains inputs/counts only; derived ratios are computed properties, not serialized fields.

Current tree facts at Phase 2 doc freeze:

- Package ABI is **v5** (`LITENPU_PKG_ABI_VERSION = 5`, `LITENPU_PKG_ABI_VERSION_MIN = 4`) in `common.py`, `driver/include/internal/litenpu_package.h`, and `software/include/litenpu_abi.h`. Runtime/emulator currently accept v4–v5; v4 leaves input prepack as `IO_PREPACK_NONE` with graph CPU PAD fallback. **Target v6-only is not implemented yet.**
- `driver/include/internal/litenpu_package.h` (split from `litenpu_hw_regs.h`) holds package header (64B), layer descriptor (64B), epilogue record (12B), IO binding (64B), layout rule `litenpu_pkg_layout64()`, and prepack helpers.
- `compiler/geometry.py` (`GeometryRules`, `geometry_for_hw`, `validate_geometry`, W4 group rules), `compiler/capabilities.py` (`FeatureBit`, `OperatorCapability`, `FUSION_REQUIREMENTS`, `required_feature_for_op`, `operator_supported`), and `compiler/diagnostics.py` (`SCHEMA_VERSION = 1`, `ExecutionClass`, `LayerDiagnostic`, `CompileDiagnostics`, `summarize_layers`/`summarize_diagnostics`/`validate_diagnostics`) exist as Phase 2 contract modules and consume generated/common canonical constants rather than holding second numeric defaults; current capability rules include the fused-LUT and geometry edge-case fixes, verified by `test/test_capability_matrix.py` (10/10 passing). Current lowering/CLI/packer wiring is Phase 4.
- `spec/capability_geometry.json`, `tools/gen_contracts.py`, and generated artifacts (`compiler/_contract_gen.py`, `driver/include/internal/litenpu_capability_gen.h`, `driver/kernel/include/uapi/litenpu_contract_gen.h`) exist; `python3 tools/gen_contracts.py --check` exits 0. The tamper reverse test (mutating a generated artifact must make `--check` fail) is implemented in `test/test_abi_compat.py` (`test_09`) and passes as part of 10/10 green `test_abi_compat.py` (and `test_capability_matrix.py` 10/10); full combined run is 20/20 passing.
- `compiler/diagnostics.py` is now aligned with this ADR: derived ratio keys are excluded from `LayerDiagnostic.to_dict()` and rejected (not accepted/ignored) by `from_dict()`. Serialized schema v1 must continue to exclude computed ratios and reject them on input.

## Decision

### 1. Independent version matrix

Versions are independent; no contract infers another contract's version from `LITENPU_DRV_VERSION` or `NPU_UAPI_ABI_VERSION`:

| Contract | Current tree | Target / policy | Incompatible-input handling |
|---|---|---|---|
| Public C API (`driver/include/litenpu.h`, `LITENPU_DRV_VERSION`) | `0x00040000` (ADR-0005 layout policy) | Reserved fields never repurposed; additive API evolution with ABI snapshot/tests; opaque `litenpu_context_t` typedef/API shape frozen Phase 2 (ADR-0007) | Compile-time/link-time ABI; ABI layout tests reject accidental breaks; runtime misuse returns public `LITENPU_ERR_*` |
| Model package ABI (`litenpu_pkg.bin`) | **v5** (`LITENPU_PKG_ABI_VERSION=5`, min accepted `4`) | **v6-only** (ADR-0012): versioned section directory/TLV; one `ExecutionPlan`; no v4/v5 acceptance/fallback; no reader shim | v4/v5 and unknown/future versions cleanly rejected before payload parsing with deterministic `LITENPU_ERR_BAD_ABI`; malformed v6 sections return `LITENPU_ERR_BAD_PACKAGE`/`LITENPU_ERR_BOUNDS`/`LITENPU_ERR_CRC_MISMATCH`; bad plan semantics `LITENPU_ERR_BAD_PLAN`; plan count `LITENPU_ERR_PLAN_COUNT` |
| ExecutionPlan / canonical tensor-layout schema | Not implemented; contract frozen in ADR-0011 | Plan/layout/quant/reloc schema v1 inside package v6; closed enums; tile-level plan; `hw_geometry` fingerprint | Unknown step kind/layout kind -> `LITENPU_ERR_BAD_PLAN`; layout bounds/overlap/hash failures -> `LITENPU_ERR_BAD_PACKAGE`; geometry fingerprint mismatch -> `LITENPU_ERR_HW_CAPS_MISMATCH` |
| `CompileDiagnostics` JSON schema | **v1** (`SCHEMA_VERSION = 1` contract module) | Schema v1 frozen; deterministic JSON, unknown fields rejected, unsupported `schema_version` rejected; derived ratios not serialized | `validate_diagnostics()`/`from_dict()` raise `ValueError`; CLI/package integration must reject invalid schema in Phase 4 |
| Backend ops vtable (`litenpu_backend_ops_t`) | **v1** (12 pointer slots, `LITENPU_BACKEND_OPS_ABI_VERSION=1`) | Versioned fixed-layout vtable; complete ops/registry/error namespace frozen in ADR-0006 | Version/field mismatch rejected at compile/registry; backend errors mapped from `-1000..-1999` namespace |
| Kernel UAPI (`driver/kernel/include/uapi/litenpu.h`) | **v1** (`NPU_UAPI_ABI_VERSION=1`) | Fixed-width, 32/64-bit layout snapshots; user/kernel header consistency; narrow bus ops (ADR-0009) | Unsupported ABI/version or malformed ioctl rejected deterministically |
| HW descriptor / CSR ABI | **HW ABI v3** (`LITENPU_HW_ABI_VERSION=3`, `CAPS0[31:24]`; legacy alias `LITENPU_ABI_VERSION` only for CSR/caps checks) | **Frozen** (ADR-0001); no RTL/CSR/CommandRing changes in refactor | Core ABI mismatch `LITENPU_ERR_BAD_ABI`/`HW_CAPS_MISMATCH`; package `required_features`/`hw_geometry` enforced |
| Legacy job scheduler ABI | **v2** (`LITENPU_JOB_ABI_VERSION=2`) | Legacy only; deleted together with LXSL/software/src in Phase 3B (ADR-0012); not a production target contract after deletion | Removed code/paths; no compatibility shim; clean-reject tests only for v4/v5 package negative fixtures (Phase 3A/4) |

### 2. Staged package v6-only implementation (accepted decisions)

The contract target is **v6-only**, with implementation boundaries:

- **Phase 2 (current)**: freeze ADR-0005..0012, public/internal headers, diagnostics schema v1 contract; keep current v5 baseline tests/ABI/corruption tests green; do not switch package ABI version. A-03 single-source spec generator (`spec/capability_geometry.json` + `tools/gen_contracts.py` generating `compiler/_contract_gen.py`/`common.py` constants, internal capability/UAPI headers, with `--check` regenerate-diff + tamper reverse test) is a Phase 2 exit deliverable: spec/generator/generated headers exist, `--check` passes, tamper gate is in `test/test_abi_compat.py` (`test_09`), and both `test_abi_compat.py` (10/10) and `test_capability_matrix.py` (10/10) are present and passing.
- **Phase 3A**: freeze v6 section directory/TLV schema, single-plan cardinality (`LITENPU_ERR_PLAN_COUNT`), tensor/layout/quant/reloc/ExecutionPlan schemas and validator rules/headers/skeleton; add **v6 schema/validator tests + v4/v5 clean-reject negative tests** (validating clean rejection semantics/deterministic error, no v4/v5 acceptance fixtures); add `test_plan_cardinality.py`, `test_reloc_contract.py`, `test_hw_geometry_fingerprint.py`, `test_plan_schedule.py`, `test_tile_pipeline.py`, `test_oracle_independence.py`, `test_golden_corpus.py`, R1 vertical slice (`ir,emulator,mockplan` 0-ULP) per plan §5.8. Current v5 baseline path remains buildable/testable in 3A as parallel control.
- **Phase 3B**: hard-delete legacy LXSL/firmware/helper/`software/src`/old headers/URI aliases/legacy harness paths (ADR-0012); **does not** remove v4/v5 package acceptance paths yet (those stay with current driver/common/emulator until Phase 4 full v6 compiler+loader exists; no board test gate before Phase 8 per E-01).
- **Phase 4**: implement full v6-only compiler emission (single plan, sections, reloc/templates, `hw_geometry`, diagnostics integration, no v4/v5 emission) and loader/runner/packer/emulator/tools accepting only v6; **remove v4/v5 accept paths** (`LITENPU_PKG_ABI_VERSION_MIN` -> 6 or equivalent single-version check); v4/v5/unknown packages cleanly rejected before parsing with `LITENPU_ERR_BAD_ABI`; end-to-end clean-reject negative tests required; no v4/v5 fallback/accept fixtures. Target remains v6-only by end before final Phase 8 verification.
- **Phase 5**: runtime executor/context/layout ops consume frozen v6 plan only; no geometry/layout derivation; **Phase 8**: final verification/gate confirms no v4/v5 compatibility acceptance remains anywhere.

### 3. Package ABI v6 section directory/TLV design constraints

Frozen constraints for Phase 3A schema + Phase 4 implementation:

- v6 package = magic + version header + **versioned section directory/TLV** (offset, size, alignment, flags, type/id, hash/checksum as specified) + payload sections. Required section kinds include: constant/weights section, ExecutionPlan section, canonical tensor/layout/quant section(s), descriptor template/reloc section(s), and `NAMES` section (optional name strings referenced by plan `source_op_index`/name fields). Reserved section id ranges (including future `PLAN_DIRECTORY`) are declared and unknown/undeclared section ids rejected cleanly.
- Validation order: magic/magic-version; v6 ABI version check (reject v4/v5/unknown **before** parsing section payloads -> `LITENPU_ERR_BAD_ABI`); directory bounds/alignment/no-overlap/duplicate ids; section size/offset within package (`LITENPU_ERR_BOUNDS`/`LITENPU_ERR_PKG_TRUNCATED`); CRC32/hash coverage (`LITENPU_ERR_CRC_MISMATCH`/`LITENPU_ERR_BAD_PACKAGE`); **exactly one** `ExecutionPlan` section (`0` or `>1` -> `LITENPU_ERR_PLAN_COUNT`; plan `tensors[].dims` must match package tensor descriptors -> `LITENPU_ERR_BAD_PACKAGE`); plan semantic validation (closed step kinds, bounds, dependency/conflict closure, `tile_loop` compatibility -> `LITENPU_ERR_BAD_PLAN`); `required_features` and `hw_geometry` fingerprint (`TILE_M/N/K`, `SIMD_K`, `LANES_N`, `DMA_BUS_WIDTH`, `ONCHIP_ARENA_BYTES` fields + covering hash compared field-by-field with CSR measured values -> `LITENPU_ERR_HW_CAPS_MISMATCH`); memory admission check (ADR-0008/A-22c) at load.
- No legacy v5 graph header/layer-table fallback, no dual parser, no "best-effort" v4/v5 reading. v4/v5/unknown version rejection tests are kept as negative fixtures; v4/v5 positive acceptance fixtures are deleted/not retained.
- Constants section and layout/quantization section are validated by the same canonical layout primitives/compiler plan rules; compiler/layout normalization decisions are frozen in package, not re-derived at runtime.
- `hw_geometry` mismatch and `required_features` mismatch are both required checks (both must pass); under `--strict-hw` mismatch cannot degrade to a warning; diagnostics must print expected vs measured fields.
- Compiler constant folding/zero-weight GEMM rejection vs legitimate user all-zero weights: compiler may reject or diagnose unsupported compile-time constant-folded/zero-weight GEMM patterns according to capability rules, but **runtime must not reject legitimate user-provided all-zero weight tensors**; all-zero weights are valid model data and must execute bit-exact like any other weights. Diagnostics/reason codes distinguish compile-time fold rejection from runtime data.

### 4. Compiler/runtime frozen plan responsibilities

- **Compiler (`IMP-COMP`)**: parse ONNX/QDQ/QAT, run explicit pass pipeline (`entry binding`, `layout_normalize`, pad elimination, concat/slice, transpose, weight plan, arena plan, fallback diagnostics), freeze canonical tensor descriptors, layout transforms, tail/padding/prepack/quantization, tile-level plan partition (using target `TILE_M/N/K`, `SIMD_K`, `LANES_N`), memory/arena/BO/lifetime plan, address-free `HWTileDesc` templates + `lp_reloc_t` relocs, closed `lp_step_kind_t` steps with `engine_id`/`waits_on`/`access[]`/`tile_loop`, `source_op_index`/`NAMES`, diagnostics/JSON, and v6 package sections. Compiler never depends on runtime backend/adapters/targets; emulator numpy implementation and frozen golden corpus remain independent of runtime layout primitives/emitter (A-05).
- **Runtime (`IMP-RT`)**: load/validate v6 package; parse/validate reloc table and apply address patches at submit; validate plan count/step kinds/access conflict closure/tile_loop/hw_geometry; enforce memory admission; execute plan mechanically via backend transport (no tile count/tail/stride/geometry calculation, no semantic lowering, no runtime dynamic scheduling/disable-overlap fallback); provide pure layout primitives module for CPU fallback/host-mock and `session_io` boundary (ADR-0011). No dynamic hook/callback dispatch.
- **Shared capability/geometry source (A-03)**: single machine-readable spec (`spec/capability_geometry.json`) is the sole truth; `tools/gen_contracts.py` generates/updates `compiler/_contract_gen.py`/`common.py` constants and C/UAPI constants (`driver/include/internal/litenpu_capability_gen.h`, `driver/kernel/include/uapi/litenpu_contract_gen.h`, boot-ROM constants as applicable) with `DO NOT EDIT` headers; `tools/gen_contracts.py --check` compares committed generated content and exits non-zero on drift; a tamper reverse test mutates a generated artifact and proves `--check` fails. `compiler/geometry.py`/`compiler/capabilities.py` only query/validate, never hold a second literal source; RTL `core/` constants are read-only assertions in tests (no RTL edits).
- **Diagnostics integration (Phase 4)**: `CompileDiagnostics` schema v1 emitted from lowering/packer/CLI/`--strict-hw` with deterministic fields/order; unsupported/failed cases represented by `UNSUPPORTED`/fallback reason codes; package metadata/JSON output schema validated by `validate_diagnostics()`; snapshot tests.

### 5. `CompileDiagnostics` schema v1 and derived ratios (normative)

`compiler/diagnostics.py` contract (Phase 2 scaffolding; integration Phase 4):

- `SCHEMA_VERSION = 1`.
- `ExecutionClass` closed set: `pure_hw`, `hybrid`, `cpu_fallback`, `unsupported`.
- `LayerDiagnostic` serialized fields (schema v1): `layer_index`, `layer_name`, `op_type`, `exec_class`, `reason_code`, `reason`, `fallback_reason` (nullable), `logical_ops`, `effective_ops`, `padded_ops`, `steps`, `hw_submissions`, `pure_hw_single_seg`. Optional aliases accepted on input for backward-compatible Python ergonomics (`name`/`index`/`layer_class`/`classification`/`code`) may be normalized; unknown keys raise `ValueError`.
- `CompileDiagnostics` serialized fields (schema v1): `schema_version`, `graph_name`, `layers[]`, `pure_hw_single_seg`; `schema_version != 1` raises `ValueError`; unknown top-level keys raise `ValueError`.
- **Computed ratios are derived, not serialized**: `effective_ratio = effective_ops/logical_ops`, `padded_ratio`/`padding_ratio = padded_ops/logical_ops`, `padded_to_effective_ratio = padded_ops/effective_ops` (0.0 when denominator is 0) are read-only properties/summary calculations. They must **not** appear in `LayerDiagnostic.to_dict()` or `CompileDiagnostics.to_dict()` serialized layer/JSON payloads, and `LayerDiagnostic.from_dict()`/`CompileDiagnostics.from_dict()` must **reject** them as unknown/unexpected fields (not silently accept/ignore). `summary()`/`summarize_layers()` may compute derived totals/ratios in-memory for people/tests, but serialized schema v1 remains counts/fields only. The current `diagnostics.py` implementation is aligned with this rule (derived keys omitted from `to_dict`, explicit rejection in `from_dict`); Phase 2/3A tests must guard against regression.
- `LayerDiagnostic.validate()` enforces non-negative finite numeric counts, non-negative ints/bools, valid class, string fields; `CompileDiagnostics.validate()` validates schema version/layers/flags; JSON uses `allow_nan=False`, deterministic sorted keys.
- `pure_hw_single_seg` on a graph is true only when explicit flag set or all layers are `pure_hw` with per-layer `pure_hw_single_seg` true (empty graph false); summary flags must match layer records.

### 6. Current status and staging

- **Frozen now (Phase 2)**: version matrix above; compiler/runtime responsibility split; diagnostics schema v1 + derived-ratio policy; A-03 spec-generator contract; package v6 section/TLV/cardinality/fingerprint/clean-reject requirements; no v4/v5 compatibility target.
- **Phase 2 exit**: ADRs/headers/diagnostics contract + A-03 `spec/` + `tools/gen_contracts.py --check` (passing) + tamper reverse test (present and passing in `test_abi_compat.py` 10/10); public/internal header ABI/self-contained tests (including `litenpu_context_t` typedef, present and passing in `test_abi_compat.py`); `test_capability_matrix.py` present and passing (10/10); current v5 baseline tests/ABI/corruption tests green; docs gate B1 resolved (docs restored, ADR 0005–0012 present). Remaining work is Phase 3A/4 (v6 schema/validator + clean-reject negatives, then v6-only switch) and later phases.
- **Phase 3A**: v6 schema/validator + v4/v5 clean-reject negative tests, ExecutionPlan/tensor layout/reloc/cardinality/schedule/tile-loop contracts and property/boundary tests, R1 vertical slice; oracle/golden corpus freeze; model plan budget tools.
- **Phase 4**: actual v6-only compiler+loader switch and v4/v5 accept-path removal with end-to-end clean-reject negatives; diagnostics wired into lowering/CLI/`--strict-hw`; geometry/capabilities call sites migrated to contract modules; package ABI version constants become 6-only.
- **Phase 5 onward**: runtime executes v6 plan only; final Phase 8 gate confirms no legacy/v4-v5 acceptance remains.
- **No RTL/CSR/CommandRing changes**.

## Consequences

- Every ABI has an explicit owner/version/reject rule; deterministic errors replace silent fallback/compatibility guessing.
- v6-only package decouples artifacts from device addresses (reloc) and binds tile geometry to bitstream via fingerprint, preventing silent miscomputation when bitstream geometry changes.
- Diagnostics JSON is stable and free of redundant derived fields; counts are authoritative and ratios reproducible.
- Phase 2 contract deliverables (spec generator/tamper test, diagnostics ratio alignment, context typedef, header/ABI/capability contract suites) are landed and green; Phase 3A/4 staging avoids deleting old acceptance paths before v6 emission/loading exists.

## Alternatives Considered

- **Keep v4/v5 compatibility matrix/readers in v6 runtime**: rejected by accepted hard-cutover decision (ADR-0012); multiplies schema/validation surface and prevents clean single-version guarantees; only clean-reject negative tests remain.
- **Serialize ratio fields in diagnostics JSON**: rejected; derived values can drift from counts and bloat schema; compute on demand and reject them in `from_dict()`.
- **Duplicate capability/geometry constants in Python/C/UAPI**: rejected; drift already caused maintenance issues; A-03 single spec + generator + `--check` + tamper test is the sole truth.
- **Defer v6 schema cardinality/fingerprint until executor implementation**: rejected; section directory shape and header fields are ABI-affecting and must be frozen before compiler/loader split (Phase 3A); Phase 4 switches actual acceptance once compiler+loader exist.
- **Runtime validates geometry/layout semantics from headers**: rejected; compiler-emitted immutable plan/reloc/hw_geometry are authoritative; runtime only validates/executes frozen data (ADR-0011).

## Verification

- Phase 2: `python3 tools/gen_contracts.py --check` exit 0 + tamper-mutation reverse test fails when tampered (both passing in `test_abi_compat.py` 10/10 and `test_capability_matrix.py` 10/10; combined 20/20 green); `test_abi_compat.py`/public header compile + ABI snapshot; diagnostics schema tests (including rejection of serialized computed ratios/unknown fields/unsupported schema version) match ADR; current v5 baseline `test_common_abi.py`/package corruption tests green; docs gate ADRs 0005–0012 present and tracked docs clean.
- Phase 3A: `test_plan_cardinality.py` (0/2/corrupt directory clean reject `LITENPU_ERR_PLAN_COUNT`), `test_reloc_contract.py`, `test_hw_geometry_fingerprint.py` (same feature_mask, different TILE_M/SIMD_K field-by-field reject), v6 schema/validator + v4/v5 clean-reject negative tests (no v4/v5 accept fixtures), `test_oracle_independence.py`, `test_golden_corpus.py`, R1 0-ULP; plan budget `tools/plan_budget.py`.
- Phase 4: v6-only positive 0-ULP, v4/v5/unknown/truncated/corrupt package clean-reject end-to-end tests, `--strict-hw` CLI diagnostics snapshots, no v4/v5 acceptance/fixture remains; Phase 8 final static/sim/hardware gates confirm v6-only and no legacy compatibility.
- `python3 tools/check_layers.py` zero non-baselined findings; `git diff --check` clean; no absolute paths.

## References

- `common.py`, `compiler/geometry.py`, `compiler/capabilities.py`, `compiler/diagnostics.py`, `compiler/packer.py`, `compiler/emulator.py`
- `driver/include/internal/litenpu_package.h`, `driver/include/internal/litenpu_hw_regs.h`, `driver/include/internal/litenpu_backend.h`, `driver/kernel/include/uapi/litenpu.h`, `software/include/litenpu_abi.h`
- `doc/adr/0001-rtl-freeze-boundary.md`, `doc/adr/0006-backend-ops-contract-and-registry.md`, `doc/adr/0007-context-ownership-and-threading.md`, `doc/adr/0011-tensor-layout-execution-plan-contract.md`, `doc/adr/0012-hard-legacy-removal-and-single-package-abi.md`
- `doc/20261216_litenpu_software_refactor_execution_plan.md` §1.3.7, §1.3.8, A-03, A-18, A-21, A-22, Phase 2/3A/4/5
