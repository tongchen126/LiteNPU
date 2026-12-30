# LiteNPU FPGA / Hardware Integration API

Reference for integrating the LiteNPU accelerator into a LiteX SoC: the `add_litenpu()` helper, the
`LiteNPUCore` wrapper, hardware capability selection (`HWFeature`), the validated `HardwareConfig`,
the CSR / `CommandRing v2` programming model, and the build artifacts that connect a bitstream to the
compiler and runtime.

**Audience:** SoC / board-target integrators who own clocks, memory, buses and pins, and who need to
know exactly what the core exposes and what must be connected. Model compilation, the C runtime and
host tooling are covered by the [SoC guide](../soc/README.md), the [targets guide](../targets/README.md)
and the [core guide](../core/README.md).

Everything here is board-independent. A target never imports the compiler, runtime or benchmarks, and
they never import a target; the only interface between the two halves is the LiteX output directory
(`csr.csv`, `soc.json`, `hw_manifest.json`).

> **Project status:** Phases P1–P9 are committed (P1 `4dcd0dc` … P9 `c5d2920`); Phase 10 cleanup (P10.S1) and documentation closeout (P10.S2) are complete and staged for the final Phase 10 commit of this refactor series; final phase-exit verification (`V-STATIC-P10`/`V-SIM-P10`/`PERF-P10`) and the Phase 10 commit remain integrator-owned (see git history and phase reports; no P10 commit hash is claimed here). This guide covers the current v6-only hardware integration contract; current tree counts are 193 root `test/test_*.py`, 42 `driver/common/*.c`, 11 generated artifacts (`GENERATED_RELS=11`, including `adapters/onnxruntime/_ep_context_gen.py` and adapter-local `adapters/onnxruntime/_ep_context_gen.h`), 22 baseline entries, and `check_layers.py` `PASS: findings=98 baselined=98 non_baselined=0`. Hardware-config manifests use the canonical 23-field `HW_CONFIG_MANIFEST_KEYS` mapping (`serialize_hw_config_manifest`/`load_hw_config_from_dir`, legacy aliases preserved, malformed values rejected). Ownership/runtime/operator guard contracts and the P10.S1 dead-code/rule-dedup audit are in [`operator_support.md`](operator_support.md) §6, [`verification_guide.md`](verification_guide.md), and [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md). Verification is host/software-only; board-level hardware testing is out of scope and not claimed.

---

## 1. Architecture contract

LiteNPU is an **overlay**: a fixed, parameterised tile engine in the FPGA fabric plus a dynamic model
package in memory. Model topology, layer sizes and weights live in `litenpu_pkg.bin`, so re-targeting
a different network regenerates the package only — never the bitstream.

| Lives in hardware (bitstream) | Lives in the soft-core (firmware) |
|---|---|
| Tile geometry, SIMD width, lanes, DMA width (`HardwareConfig`) | Layer graph, tile iteration order, address arithmetic |
| Optional feature blocks selected by `HWFeature` | Dtype/quantisation dispatch, CPU fallback for unsupported ops |
| `TensorDMA` engine (2D strided bursts, on-chip arena routing) | Package load, CRC32 and `HW_CAPS` verification |
| Descriptor ring fetch/dispatch (`CommandRing v2`) | Descriptor ring construction and doorbell updates |
| Requantise / clamp / LUT epilogue, accumulator | Cache maintenance and ownership hand-off |
| 32-bit CSR slave, W1C interrupt register | Interrupt enable policy, job scheduling |

Two consequences shape everything below:

1. **`--features` is bitstream-time.** It selects which optional datapath blocks are synthesized into
   this bitstream (`HWFeature`, `common.py:599`). It is *not* a runtime switch — changing it requires a
   new synthesis run and a new `.bit`.
2. **Capabilities are self-describing.** The synthesized configuration is readable at runtime
   (`caps0`/`caps1`/`dtype_mask`/`feature_mask`/`topology_info`) and is also written to `csr.csv`, so
   the compiler can lower a model for exactly one bitstream and the loader can refuse to run a package
   built for a different one.

---

## 2. `add_litenpu()` reference

`soc/integration.py:1164`. Call it after the CSR bus and memory controller exist (so `mode="auto"` can
see `soc.sdram`) and before the build step.

```python
def add_litenpu(
    soc,
    name: str = "litenpu",
    mode: str = "auto",
    tile_m: int = 16,
    tile_n: int = 16,
    tile_k: int = 16,
    simd_k: int = 8,
    lanes_n: int = 8,
    fifo_depth: int = 32,
    features: HWFeature | str | int = HWFeature.CNN,
    supported_dtypes: tuple[DType, ...] | None = None,
    onchip_arena_kb: int = 0,
    clock_domain: str = "sys",
    npu_clk_freq: int | float | None = None,
    with_irq: bool = False,
    vram_bytes: int | None = None,
    mem_is_device_local: bool = False,
    dma_phys_offset: int | None = None,
    phys_addr_width: int | None = None,       # inferred from m_axi.address_width, else 48
    w4_dsp_lanes: int | str = "auto",
    small_ram_style: str = "auto",
    m_axi = None,
    dma_bus_width: int | None = None,
    axi_id_width: int = 1,
    norm_max_row_bytes: int = 4096,
    resize_max_pixel_bytes: int = 1024,
    drain_lanes_override: int | None = None,
    sys_clk_hz: int = 0,
    npu_clk_hz: int = 0,
) -> LiteNPUCore
```

### 2.1 Parameters

| Parameter | Type | Default | Meaning | Constraints |
|---|---|---|---|---|
| `soc` | `SoCCore`/`SoCMini` | — | Host SoC. Needs `soc.bus` (Wishbone mode) or `soc.sdram` (native mode); CSR data width must be 32. | Non-32-bit CSR data width raises `ValueError` (`integration.py:1193`) |
| `name` | `str` | `"litenpu"` | Module name and CSR bank prefix (`<NAME>_engine_*`, `<NAME>_cmdq_*`). | Unique in the SoC; second core is conventionally `litenpu1` … `litenpu7` |
| `mode` | `str` | `"auto"` | DMA backend: `auto`, `native`, `wishbone`, `axi`. | Any other value raises `ValueError` |
| `tile_m` | `int` | `16` | Output tile rows (M). | `> 0`; the v6 package stores tile/simd geometry as `uint32` fields in the 40-byte `lp_hw_geometry_t` within `lp_pkg_v6_header_t` (no legacy packed header fields); hardware `CAPS1` fields are 8-bit and CPU fallback/software-HAL buffers cap tile dimensions at `LITENPU_MAX_TILE_DIM` (64) |
| `tile_n` | `int` | `16` | Output tile columns/channels (N). | Multiple of `lanes_n`; also multiple of DMA bytes (`core/engine.py:103`) |
| `tile_k` | `int` | `16` | Reduction depth sub-tile (K). | Multiple of `simd_k`; multiple of DMA bytes; even when `LOWBIT` |
| `simd_k` | `int` | `8` | INT8 SIMD dot-product width per PE lane. | Clamped to `dma_bus_width // 8`; `simd_k * 8 ≤ dma_bus_width` |
| `lanes_n` | `int` | `8` | Parallel output-channel PE lanes. | `tile_n % lanes_n == 0` |
| `fifo_depth` | `int` | `32` | `TensorDMA` read/write stream FIFO depth. | `None` falls back to the DMA default (`32` AXI/native, `16` Wishbone) |
| `features` | `HWFeature`/`str`/`int` | `HWFeature.CNN` | Feature mask or expression (see §3). | Parsed by `HWFeature.parse()`; out-of-range masks raise |
| `supported_dtypes` | `tuple[DType, ...]`/`None` | derived | Explicit dtype override; `None` derives from `features`. | Derivation: INT8 always, `+UINT8` with `POINTWISE`, `+INT4/UINT4` with `LOWBIT` |
| `onchip_arena_kb` | `int` | `0` | On-chip Block-RAM activation scratchpad in KiB. | `≥ 0`; `0` disables; size must be 64B-aligned and ≤ `0xFFFF` KiB |
| `clock_domain` | `str` | `"sys"` | Clock domain the engine + DMA run in. | Non-`sys` requires AXI or NativePort, never Wishbone |
| `npu_clk_freq` | `int`/`float`/`None` | `soc.sys_clk_freq` | Engine clock **reported** to tools (constant `<NAME>_NPU_CLK_FREQ` and info CSRs `0xE0`/`0xE4`/`0xE8`). | When `clock_domain == "sys"`, must be omitted or equal `round(soc.sys_clk_freq)`; async domain requires positive span `[1..0xFFFFFFFF]`; Clock generation stays the target's job |
| `sys_clk_hz` / `npu_clk_hz` | `int` | `0`/`0` | Optional info-CSR clock overrides (`LiteNPUCore` direct construction defaults to unknown clocks -> `INFO.CLOCKS_VALID=0`, clock CSRs `0`). | `add_litenpu()` derives `sys_clk_hz=round(soc.sys_clk_freq)`; an explicit non-zero `sys_clk_hz` must match it; `npu_clk_hz` is an alias for `npu_clk_freq` (conflicts raise `ValueError`) |
| `with_irq` | `bool` | `False` | Connect `core.irq` to `soc.irq` (only if `soc.irq.enabled`). | W1C `irq_status`/`irq_enable` CSRs always exist |
| `vram_bytes` | `int`/`None` | inferred | Physical DRAM capacity in bytes, exported as lo/hi constants. | `≥ 0`; `0` = unbounded |
| `mem_is_device_local` | `bool` | `False` | `False`: engine memory is the host/CPU-visible RAM (apply `dma_phys_offset`). `True`: device-local memory (PCIe card DDR). | Affects `dma_phys_offset` inference and the `topology_info` bit 0 |
| `dma_phys_offset` | `int`/`None` | inferred | `cpu_phys_addr = dma_addr + dma_phys_offset`. | `[0 .. 2^64-1]` |
| `phys_addr_width` | `int`/`None` | `None` (infer from `m_axi.address_width`, else `48`) | Physical DMA byte-address width. | `[32..64]` (`HardwareConfig.validate()`); with a supplied `m_axi`, the default is `m_axi.address_width`, while an explicit override must not exceed `m_axi.address_width` (otherwise `TensorDMAAXI` raises `ValueError`) |
| `w4_dsp_lanes` | `int`/`str` | `"auto"` | W4A8 high-half DSP lane mapping. | `"auto"` or `[0..lanes_n]` |
| `small_ram_style` | `str` | `"auto"` | `ram_style` for small ≤2-port sync RAMs. | `auto`, `block`, `distributed` |
| `m_axi` | `AXIInterface`/`None` | `None` | AXI4 master for DMA. | Must be an `AXIInterface`; supplying it forces `mode="axi"` |
| `dma_bus_width` | `int`/`None` | `128` for AXI | DMA data width. Ignored/clamped in native and Wishbone modes. | `32`, `64`, `128`, `256` |
| `axi_id_width` | `int` | `1` | AXI ID width when the interface is created internally. | — |
| `norm_max_row_bytes` | `int` | `4096` | Row buffer size for LayerNorm/RMSNorm/Softmax. | `[256..16384]`, multiple of DMA bytes |
| `resize_max_pixel_bytes` | `int` | `1024` | Pixel buffer for `RESIZE_NN`. | `[256..4096]`, multiple of DMA bytes |

### 2.2 Mode resolution

`auto` picks the fastest available path (`integration.py:1203`):

| Condition | Resolved mode | DMA interface created |
|---|---|---|
| `m_axi is not None` | `axi` | Uses the given `AXIInterface` (with `phys_addr_width=None` inferring `m_axi.address_width` and `dma_bus_width` from `m_axi.data_width`), or builds one (`data_width=dma_bus_width or 128`, `address_width=phys_addr_width or 48`, `version="axi4"`) |
| `hasattr(soc, "sdram")` | `native` | One `mode="read"` + one `mode="write"` port from `soc.sdram.crossbar` |
| otherwise | `wishbone` | Two `wishbone.Interface` masters on `soc.bus` (`<name>_rd`, `<name>_wr`) |

Mode-specific effects worth knowing before choosing:

- **`native`** takes `dma_bus_width` from the crossbar port, not from the argument, and requests
  `clock_domain="sys"` ports. With `clock_domain != "sys"` it instead creates ports in that domain plus
  `LiteDRAMNativePortCDC` bridges (`cmd_depth=16`, `wdata_depth=32`, `rdata_depth=32`) registered as
  submodules `<name>_rd_cdc` / `<name>_wr_cdc`, and a `_NativeWriteCDCDrainTracker` so `wr_done` waits
  for the write FIFO to drain into `cd_sys` (`integration.py:1277`).
- **`axi`** sets `dma_bus_width` from `m_axi.data_width` and, when `phys_addr_width` is left at
  its `None` default, `phys_addr_width` from `m_axi.address_width` (`phys_addr_width` defaults to
  `48` only when no `m_axi` is supplied; an explicit override is honored, bounded by the
  `[32..64]` `HardwareConfig` range and `m_axi.address_width`). `vram_bytes` defaults to `0`
  (unbounded) in this mode.
- **`wishbone`** uses `soc.bus.data_width` — typically 32 bits — which clamps `simd_k` to `4` and caps
  throughput far below the DRAM path. It refuses `clock_domain != "sys"` outright.
- In every mode `simd_k` is **silently clamped** to `dma_bus_width // 8`. Since weight packing depends
  on `simd_k`, the compiler must be fed this target's `csr.csv`, not a default config.

### 2.3 What you get back

`LiteNPUCore` (`soc/integration.py::LiteNPUCore`) is a `LiteXModule` with `AutoCSR`; its three CSR sub-banks are laid
out as `engine` (offsets `0x00..0xB4`), `cmdq` (`0xB8..0xD8`) and `info` (`0xDC..0xF8`, bank size
`0xFC` bytes). The legacy `engine`+`cmdq` map `0x00..0xD8` is unchanged byte-for-byte.

| Attribute | Type | Purpose |
|---|---|---|
| `cfg` | `HardwareConfig` | Resolved (post-clamp/validation) configuration |
| `clock_domain` | `str` | Effective engine clock domain |
| `engine` | `TileEngine` or `_EngineCDCBridge` | CSR bank + status/IRQ; the bridge mirrors all CSRs into `cd_npu` when asynchronous |
| `cmdq` | `CommandRingCSR` | `CommandRing v2` ring/doorbell/trace CSR bank (`0xB8..0xD8`) |
| `info` | `EngineInfoCSR` | Read-only HWD info, clocks, config CRC32 & monotonic lifetime busy/stall CSRs (`0xDC..0xF8`) |
| `sys_clk_hz` / `npu_clk_hz` | `int` | Reported clocks latched into `info` (`0` when directly constructed without clocks) |
| `npu_engine` | `TileEngine` | The datapath instance itself (renamed into `cd_npu` when asynchronous) |
| `dma` | `TensorDMA` | Memory-side DMA engine; expose `.m_axi` for AXI, ports are already wired otherwise |
| `m_axi` | `AXIInterface`/`None` | Master to wire to pads/interconnect (AXI mode only) |
| `irq` | `Signal` | `= (engine.irq_status & engine.irq_enable) != 0`; level, W1C-cleared |

Constants added to `soc` (visible in `csr.csv` as lowercase `constant` rows) are listed in §6.

### 2.4 Minimal target

```python
# $TARGET (e.g. targets/<board>_litenpu_baremetal.py) — relative layout only.
from litex.soc.cores.xadc import S7SystemMonitor        # board-dependent monitor core
from litex.soc.integration.soc_core import SoCCore

from litenpu.common import HWFeature
from litenpu.soc import add_litenpu, add_litenpu_jtag_cable, add_litenpu_sysmon_constants


class MySoC(SoCCore):
    def __init__(self, platform, sys_clk_freq=100e6, **kwargs):
        kwargs.setdefault("uart_name", "serial")
        SoCCore.__init__(self, platform, sys_clk_freq,
                         ident="LiteNPU SoC", **kwargs)

        add_litenpu_jtag_cable(self, "digilent_hs2")       # -> LITENPU_JTAG_CABLE

        # Memory MUST exist before add_litenpu() for mode="auto" to select NativePort.
        self.add_sdram("sdram", phy=..., module=..., l2_cache_size=0)

        self.xadc = S7SystemMonitor()
        add_litenpu_sysmon_constants(self)                 # -> LITENPU_XADC_*

        self.litenpu = add_litenpu(
            self,
            name            = "litenpu",
            mode            = "auto",
            features        = HWFeature.parse("CNN+LOWBIT"),
            tile_m=16, tile_n=16, tile_k=16,
            simd_k=8, lanes_n=8,
            onchip_arena_kb = 64,
            with_irq        = True,
        )
```

---

## 3. `HWFeature` reference

`common.py:599`, an `IntFlag`. Bit 0..3 are orthogonal datapath blocks; presets are simply OR-ed
combinations living in the same namespace.

| Name | Value | Synthesizes | Principal operators |
|---|---:|---|---|
| `CORE_BASE` | `0x00` | PE array, accumulator, epilogue, ping-pong buffers, `CommandRing`, tile FSM | INT8 GEMM/linear, symmetric weights |
| `POINTWISE` | `0x01` | `PointwiseEngine`, `LutTableBuffer`, `DMA2DOpEngine`, stream mux | UINT8/asymmetric quant, Add/Mul, 256B LUT activation, 2D copy/fill/resize/gather |
| `SPATIAL2D` | `0x02` | `Spatial2DUnit` + line buffers | On-the-fly im2col / dilated Conv2D, depthwise Conv2D, Max/Avg/GlobalAvgPool |
| `TRANSFORMER` | `0x04` | `TileTransposeUnit`, `NormReduceEngine` | Dynamic activation BMM, transpose, LayerNorm, RMSNorm, row Softmax |
| `LOWBIT` | `0x08` | `WeightUnpacker` | W4A8 INT4/UINT4, per-channel and group quant |

| Preset | Value | Composition |
|---|---:|---|
| `CORE_BASE` | `0x00` | — (base datapath only) |
| `CNN` *(default)* | `0x03` | `POINTWISE \| SPATIAL2D` |
| `SEQ_TF` | `0x05` | `POINTWISE \| TRANSFORMER` |
| `VIT` | `0x07` | `POINTWISE \| SPATIAL2D \| TRANSFORMER` |
| `FULL` | `0x0F` | `POINTWISE \| SPATIAL2D \| TRANSFORMER \| LOWBIT` |

### 3.1 Expression grammar

`HWFeature.parse()` (`common.py:613`) accepts an `HWFeature`, an `int`, a hex/numeric string, a preset
name, or a `+`/`-` expression. `|` and `,` are aliases for `+`. Names are case-insensitive and tolerate
the prefixes `litenpu_feat_`, `hwfeature.` and `feat_`.

| Input | Result | Note |
|---|---|---|
| `"CNN"` | `0x03` | Preset |
| `"CNN+LOWBIT"` | `0x0B` | Preset plus one block |
| `"FULL-TRANSFORMER"` | `0x0B` | Subtraction: `0x0F & ~0x04` |
| `"POINTWISE\|SPATIAL2D"` | `0x03` | `\|` alias |
| `"pointwise"` | `0x01` | Case-insensitive |
| `"0x0F"`, `"15"` | `0x0F` | Numeric form |
| `"none"`, `"base"`, `"0"` | `0x00` | `CORE_BASE` aliases |

Invalid tokens, empty strings and masks outside `0x00..0x0F` raise `ValueError`.
`HWFeature.format_expr()` produces the canonical form used in `csr.csv`
(`<NAME>_FEATURES_EXPR`) and in `hw_manifest.json` (`hw_config.features`): a preset name when the mask
matches one exactly, otherwise `+`-joined atomic block names. Note the round trip is not always the
input string — `"CNN+LOWBIT"` and `"FULL-TRANSFORMER"` both normalize to
`"POINTWISE+SPATIAL2D+LOWBIT"` (`0x0B`), which is not itself a preset. Compare masks, not strings.

### 3.2 How required features and package geometry are recorded and checked

1. **Compiler** emits the v6-only package (`LITENPU_PKG_ABI_VERSION=6`; no minimum-accepted-version
   constant). The 128-byte `lp_pkg_v6_header_t` carries **`required_features`** at offset 24 (rather than
   legacy header flag bytes), a 40-byte `lp_hw_geometry_t` (`uint32` `tile_m`/`tile_n`/`tile_k`/`simd_k`/
   `lanes_n`/`dma_bus_width`/`onchip_arena_bytes` plus FNV-1a64 `hash`), and a versioned section
   directory/TLV (`EXEC_PLAN`, `TENSORS`, `STEPS`, `BUFFERS`, `TEMPLATES`, `RELOCS`, `NAMES`,
   `CONSTANTS`) holding exactly one immutable `ExecutionPlan`. Header `flags` and reserved bytes
   must be zero. `CONSTANTS` uses the LCP2 header/regions (weights, epilogue, params, aux, 128-byte
   `LOP1` `OpRecord` records, 64-byte `V6IoRecord` I/O records) and `TEMPLATES` holds real 64-byte
   `HWTileDesc` descriptors patched by `lp_reloc_t`. v4/v5/unknown ABI versions are rejected before
   payload parsing with `LITENPU_ERR_BAD_ABI`; legacy v5 header/descriptor readers and v4/v5
   acceptance paths are removed.
2. **Hardware** reports its synthesized mask in `engine.feature_mask` (`0x40`) and its tile/DMA/
   on-chip geometry in the `CAPS0`/`CAPS1`/capability registers and `csr.csv`.
3. **Loader** (`lp_pkg_load_and_validate_ctx` / `lp_plan_validate_v6_package_ctx` production context
   path; `driver/common/litenpu_plan_loader.c`, the five `driver/common/litenpu_plan_validator*.c` owner modules behind declaration-only `driver/include/internal/litenpu_plan_validator_internal.h`) builds an explicit
   validation context from device capabilities (`hw_geometry`, available features, dtype mask,
   on-chip bytes), runs the single-pass validator with structured diagnostics (including all
   view-hardening checks), and evaluates every template with the generated full-config descriptor
   rules. Structural-only validation is selected by clearing
   `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG` in that context. It rejects the
   package with `LITENPU_ERR_HW_CAPS_MISMATCH` when `(required_features & ~available_features) != 0`
   (or a template lacks a required feature), `LITENPU_ERR_BAD_PACKAGE` for other descriptor/config
   contract violations, `LITENPU_ERR_ARENA_TOO_SMALL` for evaluator on-chip capacity/overflow
   (`EACCES`), and `LITENPU_ERR_INVALID_ARG` for unknown context flags; any `hw_geometry` field
   (`tile_m`, `tile_n`, `tile_k`, `simd_k`, `lanes_n`, `dma_bus_width`, `onchip_arena_bytes`)
   mismatch is rejected and the stored FNV-1a64 geometry hash must match the fields. Admission
   separately rejects model-resident memory shortfalls (`NO_MEM`) or a plan whose
   `total_onchip_bytes` exceeds on-chip capacity (`ARENA_TOO_SMALL`). Descriptor `operand.align` is
   metadata-only (computed/reported, not enforced).
4. **CPU fallback** is explicit in the v6 plan (`COMPUTE_CPU` steps chosen at compile time); the
   loader does not silently fall back when a required feature bit or geometry field is missing.

So a `CNN` bitstream cannot run a package compiled for `FULL`, and lowering with `--features` that
differ from the target's `csr.csv` produces a package that the loader refuses at load time (not at the
first wrong tile).

The C runtime supports v6 load, model/IO metadata,
capability/geometry/admission validation through loader Option A context/full-config evaluation
(including public `litenpu_load_diag_t` required/available diagnostics and cumulative per-core
ONCHIP admission/affinity/binding/reclaim), zero-allocation binding/reloc patching, and production
inference execution through the mechanical serial ExecutionPlan executor/runner/context paths,
including context scheduler/BO ownership, coalesced exact-range sync, fused input/output staging,
direct-IO caller-BO zero-copy bindings for eligible RAW plans, CPU-fallback packed-weight mapping,
and HW `IM2COL_NEEDED` prepass/grouped scratch support. `-9 LITENPU_ERR_UNSUPPORTED_OP` remains only
for genuinely unsupported capability/contract gates (for example active `tile_loop.pipe_depth > 0`,
the reserved/removed `LITENPU_BATCH_FLAG_SPREAD` bit, and unsupported op/dtype/layout
combinations), not blanket execution deferral. The 64B `HWTileDesc` field/bitfield/evaluator/rule
contract is generated from `spec/plan_contract.json` by `tools/gen_contracts.py` into
`compiler/_hw_desc_contract_gen.py` and
`driver/include/internal/litenpu_hw_desc_contract_gen.h`; the generator enforces structural
invariants and dynamic capability feature bits from the spec (no hardcoded `_HWD_FEATURE_NAMES`;
`align_semantics: metadata_only`), `compiler/plan_emitter.py` runs a final `check_config`
self-check over every emitted descriptor (`EMITTED_DESCRIPTOR_CONTRACT`, emitted bytes unchanged),
and read-only boot-ROM contract-parity tests cover `software/` headers/code. The kernel
table-driven full-config validator replaces the handwritten branch in `driver/kernel/core/npu_graph.c`
(legacy lint exemption removed; `_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` empty), consumes generated
helpers, accepts address-free TILE/OP_SET_BASE/OP_NOP_FENCE templates via UAPI ABI v3 graph-create v2
structural relocs, caches per-segment graph handles, maps `GROUP_WAIT` to `NPU_BATCH_GROUP_FENCE`,
and removes/reserved-rejects `NPU_BATCH_SPREAD` (`-EOPNOTSUPP`; unknown `-EINVAL`). Kernel UAPI v1/v2
structure layouts remain versioned; the active ABI is v3 (device reports `abi_version = 3`).
`compiler/plan_emitter.py` remains the sole op→descriptor emitter (`litenpu_emit_*` removed;
`litenpu_cmd_builder.c` is a 149-line graph container/reloc/finalize module; shared
`litenpu_reloc_binding.c` is in the kernel shared subset and 42 `driver/common/*.c` modules include
the split runner owner modules `litenpu_runner.c`/`_io`/`_templates`/`_kg`/`_async`/`_rows` behind
declaration-only `litenpu_runner_internal.h` and owner-only `litenpu_runner_private.h`). Non-legacy
runtime layout/stride/tail/weight/tile/group geometry is consolidated in approved `lp_layout_*`
modules (`litenpu_layout.c`/`litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c`
helper) with `litenpu_exec_io.c` as the user-tensor boundary in the five-owner split execution core
(`litenpu_exec_core.c`, `litenpu_exec_io.c`, `litenpu_exec_shape_cache.c`,
`litenpu_exec_async.c`, `litenpu_exec_error.c`); the runtime probe guard is active over
test/profiling embedded-C harness strings (`runtime_probe_direct_field_access`). See
[`api_software.md`](api_software.md#5-package-binary-abi-guarantees) for the full package ABI and
[`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md) for the P1–P10 refactor
summary.

---

## 4. `HardwareConfig`

`common.py`, frozen dataclass — the single source of truth for one engine instance. It is built
inside `add_litenpu()`, exported to `csr.csv` / `hw_manifest.json` via
`serialize_hw_config_manifest()` (keys are exactly `dataclasses.fields(HardwareConfig)` in
dataclass order, driven by the single `HW_CONFIG_MANIFEST_KEYS` mapping), and reconstructed by
`load_hw_config_from_dir()` (`common.py`) through that same mapping.

| Field | Type | Default | Meaning |
|---|---|---:|---|
| `abi_version` | `int` | `3` | HW ABI (CSR + `HWTileDesc` layout), exposed in `CAPS0[31:24]`. Distinct from the package ABI: v6-only (`LITENPU_PKG_ABI_VERSION=6`), with v4/v5/unknown rejected `LITENPU_ERR_BAD_ABI` |
| `tile_m` | `int` | `16` | Output tile rows |
| `tile_n` | `int` | `16` | Output tile columns |
| `tile_k` | `int` | `16` | Reduction sub-tile depth |
| `simd_k` | `int` | `8` | SIMD dot-product width |
| `lanes_n` | `int` | `8` | Parallel output lanes |
| `dma_bus_width` | `int` | `128` | DMA data width in bits |
| `num_engines` | `int` | `1` | Engines described by this config (`≥ 1`) |
| `features` | `HWFeature` | `CNN` | Feature mask (parsed in `__post_init__`) |
| `supported_dtypes` | `tuple[DType, ...]` | derived | Derived from `features` unless overridden |
| `sp_linebuf_bytes` | `int` | `16384` | `Spatial2DUnit` line-buffer budget; `0` or a DMA-multiple |
| `pw_chunk_bytes` | `int` | `1024` | Pointwise streaming chunk |
| `onchip_arena_bytes` | `int` | `0` | On-chip scratchpad capacity |
| `phys_addr_width` | `int` | `48` | Physical DMA byte-address width |
| `mem_is_device_local` | `bool` | `False` | Device-local memory (PCIe card DDR) |
| `vram_bytes` | `int` | `0` | Physical memory capacity (`0` = unbounded) |
| `dma_phys_offset` | `int` | `0` | CPU→DMA address offset |
| `cmdq_fifo_depth` | `int` | `32` | Descriptor prefetch FIFO |
| `max_ring_order` | `int` | `16` | Largest accepted `ring_order` |
| `w4_dsp_lanes` | `int`/`"auto"` | `"auto"` | W4A8 DSP lane mapping |
| `small_ram_style` | `str` | `"auto"` | `ram_style` for small sync RAMs |
| `norm_max_row_bytes` | `int` | `4096` | Norm/Softmax row buffer |
| `resize_max_pixel_bytes` | `int` | `1024` | `RESIZE_NN` pixel buffer |

Derived properties used throughout the ABI: `onchip_arena_kb`, `vram_bytes_lo/hi`,
`dma_phys_offset_lo/hi`, `feature_mask`, `features_expr`, `dtype_mask`, `topology_info_word`,
`hw_caps_word0` / `hw_caps_word1`.

### 4.1 Validation rules (`HardwareConfig.validate()`, `common.py:911`)

| Rule | Failure |
|---|---|
| `tile_m`, `tile_n`, `tile_k` positive; `num_engines ≥ 1` | `ValueError` |
| `tile_k % simd_k == 0` | `ValueError` |
| `tile_n % lanes_n == 0` | `ValueError` |
| `dma_bus_width ∈ {32, 64, 128, 256}` **and** `≥ simd_k * 8` | `ValueError` |
| `LOWBIT` ⇒ `tile_k` even | `ValueError` |
| `sp_linebuf_bytes == 0` or a positive multiple of `dma_bus_width // 8` | `ValueError` |
| `pw_chunk_bytes` positive multiple of DMA bytes | `ValueError` |
| `onchip_arena_bytes == 0` or a multiple of `max(dma_bytes, 64)`, and `≤ 0xFFFF KiB` | `ValueError` |
| `phys_addr_width ∈ [32..64]` | `ValueError` |
| `vram_bytes ≥ 0`; `dma_phys_offset ∈ [0..2^64-1]` | `ValueError` |
| `cmdq_fifo_depth` a power of two in `[2..128]` | `ValueError` |
| `max_ring_order ∈ [5..31]` | `ValueError` |
| `w4_dsp_lanes == "auto"` or `∈ [0..lanes_n]` | `ValueError` |
| `small_ram_style ∈ {auto, block, distributed}` | `ValueError` |
| `norm_max_row_bytes ∈ [256..16384]` **and** a multiple of DMA bytes | `ValueError` |
| `resize_max_pixel_bytes ∈ [256..4096]` **and** a multiple of DMA bytes | `ValueError` |

> The v6 **package ABI** stores geometry as `uint32` fields in the 40-byte `lp_hw_geometry_t`
> inside `lp_pkg_v6_header_t` (with an FNV-1a64 `hash`); there is no legacy packed tile/simd header
> encoding. The loader validates every geometry field against device capabilities and
> rejects mismatches with `LITENPU_ERR_HW_CAPS_MISMATCH`. `HardwareConfig.validate()` itself does
> not enforce the hardware `CAPS1` 8-bit field / `LITENPU_MAX_TILE_DIM` (64) practical ceiling.

`TileEngine` adds four more geometry checks at construction (`core/engine.py:88`):
`dma_bus_width % (simd_k * 8) == 0`, `tile_k % dma_bytes == 0`, `tile_n % dma_bytes == 0`, and the
weight-step width `lanes_n * simd_k * 8` must be an integer multiple of (or divide) `dma_bus_width`.

Practical defaults that satisfy all of the above: `tile_m=16, tile_n=16, tile_k=16, simd_k=8,
lanes_n=8, dma_bus_width=128`. With `--dma-bus-width 256` prefer `tile_n`/`tile_k` multiples of `32`
(the RK-XCKU5P reference targets use `32/32/32` tiles with `simd_k=16`, `lanes_n=16`, and a
`128 KiB` on-chip arena). On KU5P and XC7K70T targets, Phase 1 CDC XDC constraints are enabled by
default for asynchronous NPU clocks (`--no-cdc-xdc` disables them).

---

## 5. CSR programming model

### 5.1 Bank layout

One `LiteNPUCore` contributes three 32-bit CSR banks (the legacy two-bank subset `0x00..0xD8` is
preserved exactly; the third read-only bank extends it to `0xF8`):

| Bank | CSR prefix | Offsets | Contents |
|---|---|---|---|
| `engine` | `<name>_engine_*` | `0x00 .. 0xB4` | Capabilities, single-tile config, telemetry, `BASE_REG[0..7]`, watchdog, W1C IRQ, topology |
| `cmdq` | `<name>_cmdq_*` | `0xB8 .. 0xD8` | `CommandRing v2` ring base/order, `wptr` doorbell, `rptr`, fence sequence, error index |
| `info` | `<name>_info_*` | `0xDC .. 0xF8` | HWD info flags, configured clocks, CRC32 config fingerprint, 64-bit monotonic lifetime busy/stall counters |

The 32-bit register bank footprint is `LITENPU_REG_BANK_BYTES = 0xFC`; the per-core bank stride
remains `0x800` bytes (`litenpu_pcie_csr_map()` pins core 0 at `0x2000`, cores 1..7 from `0x8000` in
`0x800` steps).

The engine bank is declared once in `core/csr_defs.py:62` (`attach_engine_csrs`) and used by both the
synchronous `TileEngine` and the asynchronous `_EngineCDCBridge`, so names, resets and offsets are
identical in both cases (`core/csr_defs.py:204` attaches the queue ports).

### 5.2 Engine bank (`0x00 .. 0xB4`)

| Offset | Register | R/W | Content |
|---:|---|---|---|
| `0x00` | `caps0` | ro | `[31:24]` abi, `[23:16]` `simd_k`, `[15:8]` `lanes_n`, `[7:0]` DMA bytes |
| `0x04` | `caps1` | ro | `[31:24]` `tile_m`, `[23:16]` `tile_n`, `[15:8]` `tile_k`, `[7:0]` `num_engines` |
| `0x08` | `dtype_mask` | ro | bit `d` = `DType d` supported |
| `0x0C` | `ctrl` | rw | `[0]` `start` (pulse), `[1]` `soft_reset` (pulse) |
| `0x10` | `status` | ro | `[0]` `busy`, `[1]` `done`, `[2]` `dma_err`, `[3]` `cfg_err`, `[4]` `dma_timeout` |
| `0x14` | `flags` | rw | tile flags, see below |
| `0x18` | `in_base` | rw | Primary input byte base (or `AddrSpaceID`-relative offset) |
| `0x1C` | `weight_base` | rw | Packed weight tile base |
| `0x20` | `epi_base` | rw | Channel epilogue table (`12 * TN` bytes) base |
| `0x24` | `out_base` | rw | Output base |
| `0x28` | `in_row_stride` | rw | Input row byte stride |
| `0x2C` | `out_row_stride` | rw | Output row byte stride |
| `0x30` | `k_len` | rw | Reduction depth `K`, or `row_bytes` / `pixel_bytes` for pointwise/DMA ops |
| `0x34` | `quant_cfg` | rw | requant/clamp/residency flags, see below |
| `0x38` | `perf_cycles` | ro | NPU cycles of the last execution (whole ring batch if the ring ran, else the last single tile) |
| `0x3C` | `perf_stall_cycles` | ro | DMA stall cycles for the last execution |
| `0x40` | `feature_mask` | ro | Synthesized `HWFeature` mask |
| `0x44` | `in2_base` | rw | Secondary input base (`ADD`/`MUL`, `BMM`, spatial `c_blocks`) |
| `0x48` | `in2_stride` | rw | Secondary input row stride, or 256B `lut_base` for GEMM/`SPATIAL2D`/`LUT_ACT` |
| `0x4C` | `spatial_cfg` | rw | `[31:16]` `in_h`, `[15:0]` `in_w` or streaming `num_rows` |
| `0x50` | `window_cfg` | rw | `[31:28]` kh, `[27:24]` kw, `[23:20]` sh, `[19:16]` sw, `[15:12]` dh, `[11:8]` dw, `[7:0]` aux mode |
| `0x54` | `pad_zp_cfg` | rw | `[31:24]` pad_t, `[23:16]` pad_l, `[15:8]` in2_zp, `[7:0]` in_zp |
| `0x58` | `tile_coord` | rw | `[31:16]` `out_w`, `[15:0]` `oh_start` |
| `0x5C` | `addr_space_cfg` | rw | single-tile `w15` word: `[2:0]` in, `[5:3]` w, `[8:6]` epi, `[11:9]` out, `[14:12]` in2, `[17:15]` lut |
| `0x60`+`8k` / `0x64`+`8k` | `base_reg{k}_lo` / `_hi` | rw | 64-bit physical base for `AddrSpaceID k`, `k = 0..7` |
| `0xA0` | `dma_timeout_cycles` | rw | Watchdog threshold in NPU cycles (`0` = disabled; reset `0x00100000`) |
| `0xA4` | `irq_status` | rw (W1C) | `[0]` `fence_done`, `[1]` `err_halt` |
| `0xA8` | `irq_enable` | rw | `[0]` enable `fence_done`, `[1]` enable `err_halt` |
| `0xAC` | `topology_info` | ro | `[0]` device-local, `[7:1]` `phys_addr_bits`, `[15:8]` `cmdq_fifo_depth`, `[20:16]` `max_ring_order`, `[31:21]` `onchip_kb` |
| `0xB0`/`0xB4` | `vram_bytes_lo` / `_hi` | ro | 64-bit physical memory capacity |

`flags` (`0x14`) bitfields:

| Bits | Field | Meaning |
|---:|---|---|
| `0` | `accum_init` | Overwrite accumulator on the first K step (reset `1`) |
| `1` | `accum_out` | Run epilogue and write the output tile (reset `1`) |
| `2` | `per_channel` | Index epilogue record `n` instead of broadcasting record `0` (reset `1`) |
| `7:3` | `op_mode` | `HWOpMode`: 0 GEMM, 1 DW_CONV, 2 MAXPOOL, 3 AVGPOOL, 4 ADD, 5 MUL, 6 LUT_ACT, 7 DMA_2D_OP, 8 TRANSPOSE_2D, 9 BMM_DYN, 10 LAYERNORM, 11 RMSNORM, 12 ROW_SOFTMAX |
| `11:8` | `in_dtype` | Input 1 `DType` code |
| `15:12` | `w_dtype` | Weight / input 2 `DType` code |
| `23:16` | `m_valid` | Active rows `[1..tile_m]`; `0` = full tile |
| `27:24` | `out_dtype` | Output `DType` code |
| `28` | `fused_lut` | Pass epilogue bytes through the 256B LUT |
| `29` | `asym_w_zp` | Apply `- w_zp * row_sum_x` compensation |
| `30` | `modifier_flag` | `BROADCAST_IN2`, `TRANSPOSE_B`, or `GROUP_QUANT` |
| `31` | `spatial_im2col` | On-the-fly spatial sliding window |

`quant_cfg` (`0x34`) bitfields: `[7:0]` `out_zp`, `[15:8]` `clamp_min` (reset `0x80`), `[23:16]`
`clamp_max` (reset `0x7F`), `[24]` `reuse_epi`, `[25]` `sp_cache_reset`, `[26]` `tile_blocked_in`,
`[27]` `reuse_lut`, `[28..31]` 5th bits of `sw`/`sh`/`kw`/`kh`.

### 5.2b Info & monotonic telemetry bank (`0xDC .. 0xF8`)

The read-only `<name>_info_*` bank is declared once in `core/csr_defs.py` (`attach_info_csrs()` /
`EngineInfoCSR`) and placed after `CommandRingCSR` so all old offsets `0x00..0xD8` stay untouched.

| Offset | Register | R/W | Content |
|---:|---|---|---|
| `0xDC` | `hw_info` | ro | HWD info flags (see below) |
| `0xE0` | `npu_clk_hz` | ro | Configured NPU/TileEngine clock in Hz (`0` = unknown) |
| `0xE4` | `sys_clk_hz` | ro | Configured SoC/system clock in Hz (`0` = unknown) |
| `0xE8` | `hw_config_id` | ro | Deterministic 32-bit CRC32 hardware configuration fingerprint (`0` is a legal CRC value; check `CONFIG_ID_VALID`) |
| `0xEC`/`0xF0` | `total_busy_cycles_lo` / `_hi` | ro | 64-bit monotonic cumulative NPU busy cycles |
| `0xF4`/`0xF8` | `total_stall_cycles_lo` / `_hi` | ro | 64-bit monotonic cumulative NPU stall cycles |

`hw_info` (`0xDC`) bitfields:

| Bits | Field | Meaning |
|---:|---|---|
| `0` | `CLOCKS_VALID` | `1` when both `sys_clk_hz` and `npu_clk_hz` are valid (`> 0`); direct `LiteNPUCore` construction defaults clocks to `0` -> `0` |
| `1` | `MONOTONIC_TELEMETRY` | Always `1` for this RTL (monotonic lifetime counters present) |
| `2` | `CLOCK_DOMAIN_ASYNC` | `1` when the TileEngine/DMA run in an asynchronous `clock_domain != "sys"` |
| `3` | `CONFIG_ID_VALID` | `1` when `hw_config_id` is a computed CRC32 (software must use this bit rather than testing `hw_config_id != 0`) |
| `15:8` | `INFO_ABI_VERSION` | `1` |

`hw_config_id` is a deterministic CRC32 computed by `compute_hw_config_id()` over the canonical 23
`HardwareConfig` fields (`serialize_hw_config_manifest()`) plus `sys_clk_hz`, `npu_clk_hz`, and the
async-domain flag; no timestamps, paths, or environment data enter the CRC. `add_litenpu()` derives
`sys_clk_hz = round(soc.sys_clk_freq)`, requires synchronous mode (`clock_domain == "sys"`) to omit
`npu_clk_freq` or pass the same frequency, requires asynchronous mode to pass a positive
`npu_clk_freq`, validates `0 < eff <= 0xFFFFFFFF`, writes both clock CSRs + `hw_config_id`, and keeps
`<NAME>_NPU_CLK_FREQ` equal to the effective NPU clock.

Monotonic counter semantics:
- `total_busy_cycles` increments on exactly the cycles the old per-execution `perf_cycles` counter
  increments (whole `CommandRing v2` activation `batch_cycles` when the ring runs, otherwise the
  direct single-tile busy cycles); `total_stall_cycles` mirrors the old `perf_stall_cycles`
  increment condition (`perf_cycle_inc & any_stall`). The two paths are mutually exclusive across
  `use_cmdq_perf` transitions (no double count or missed cycle). Each 64-bit counter is split into
  32-bit low + carry into high to avoid a 64-bit adder timing path.
- **Old per-execution counters preserved:** `perf_cycles` (`0x38`) and `perf_stall_cycles` (`0x3C`)
  keep their previous behavior — reset/restarted per activation (`start`, `soft_reset`, and the
  `CommandRing` activation boundary/`cmdq.ctrl.abort`). In async mode, stale final values from the
  previous activation are not exposed at a new activation start: `sys_cmdq_cyc/stl` are read as `0`
  until a CDC snapshot with `sys_perf_wptr == cmdq.wptr` arrives, and the direct single-tile count is
  read as `0` while `tile_pending_sys | tile_inflight_sys`.
- **Lifetime counters reset ONLY on hardware/clock-domain reset:** `total_busy_cycles_*` and
  `total_stall_cycles_*` are NOT cleared by `engine.ctrl.soft_reset`, `cmdq.ctrl.abort`, tile abort,
  `start_req`, or the reset/abort drain fence; they continue monotonically across all activations and
  recoveries. Software must sample 32-bit lo/hi carefully (or use a snapshot) around a rare lo wrap.
- In asynchronous `cd_npu` mode the snapshot toggle-handshake carries `snap_wptr_hold` ->
  `sys_perf_wptr` and `snap_total_{busy,stall}_{lo,hi}_hold` -> `sys_total_{busy,stall}_{lo,hi}` on
  the same NPU latch edge and sys capture edge, alongside the existing `rptr`/`completed_seq`/status
  fields (torn-free, no per-cycle handshake storm; slow perf/total refreshes are tick-qualified every
  1024 NPU cycles while the snapshot channel is idle, while fast pointer/status/wptr/error changes
  trigger immediately).

### 5.3 Command queue bank (`0xB8 .. 0xD8`)

| Offset | Register | R/W | Content |
|---:|---|---|---|
| `0xB8` | `ctrl` | rw | `[0]` `abort` (pulse): drain in-flight DMA, reset `wptr`/`rptr`/`completed_seq`/errors |
| `0xBC` | `status` | ro | `[0]` `busy`, `[1]` `idle`, `[2]` `err`, `[3]` `dma_err`, `[4]` `cfg_err`, `[5]` `dma_timeout`, `[15:8]` `fifo_depth`, `[31:16]` `onchip_kb` |
| `0xC0`/`0xC4` | `ring_base_lo` / `_hi` | rw | 64B-aligned physical base of the descriptor ring |
| `0xC8` | `ring_order` | rw | `log2(descriptors)`, valid `[5..16]`, reset `10` (`1024` × 64B = 64 KiB) |
| `0xCC` | `wptr` | rw | Monotonic producer pointer; **writing it is the doorbell** |
| `0xD0` | `rptr` | ro | Monotonic consumer/retire pointer |
| `0xD4` | `completed_seq` | ro | Count of completed `IRQ_FENCE` descriptors |
| `0xD8` | `err_idx` | ro | Faulting `rptr`; slot = `err_idx & ((1 << ring_order) - 1)` |

`wptr` is a device-readback register: reads return the last value written by the CPU (or `0` after an
abort/soft reset), while `rptr`/`completed_seq` are hardware status. A ring is "caught up" when
`wptr == rptr` and `status.idle == 1`; more than `2^ring_order` outstanding descriptors raises
`cfg_err` and halts.

### 5.4 Single-tile flow (`ctrl.start`)

Used by the `LITENPU_SUBMIT_FLAG_SINGLE_TILE` debug dispatch path (`driver/common/litenpu_scheduler.c`)
for one descriptor at a time and by debug tooling. Program every config register first, then pulse
`start`; the engine latches the whole configuration atomically at tile start.

```python
# One tile, one engine. `eng` is a little accessor over the <name>_engine_* bank.
eng.write_flags(        op_mode=HWOpMode.GEMM, in_dtype=DType.INT8, w_dtype=DType.INT8,
                        out_dtype=DType.INT8, m_valid=m_valid)
eng.write_quant(        out_zp=out_zp, clamp_min=clamp_min, clamp_max=clamp_max)
eng.write_addr(         in_base=in_off, weight_base=w_off, epi_base=epi_off,
                        out_base=out_off, in_row_stride=in_stride, out_row_stride=out_stride)
eng.write(word_off=0x30, k_len=k_len)
eng.write(word_off=0x5C, addr_space_cfg)      # AddrSpaceID nibbles; 0 = raw BASE_REG[0]
eng.write(word_off=0x0C, 1 << 0)              # ctrl.start

while True:
    st = eng.read(word_off=0x10)               # status
    if st & (1 << 3): raise ConfigError(st)    # cfg_err
    if st & (1 << 4): raise TimeoutError(st)   # dma_timeout
    if st & (1 << 2): raise DmaError(st)       # dma_err
    if st & (1 << 1): break                    # done (writes already drained)
cyc, stall = eng.read(0x38), eng.read(0x3C)
```

Notes:
- `ctrl.start` is a pulse; a second `start` while `busy` is ignored, so poll `done` before reprogramming.
- `done` is asserted only after the write path has drained, so a following CPU read needs only cache
  maintenance (`sync_for_cpu`), not a separate fence.
- `perf_cycles`/`perf_stall_cycles` are per-execution and reset at `start`/`soft_reset`.
- In `CommandRing v2` mode they report the current/most recent ring activation's
  `batch_cycles`/`batch_stall_cycles`: they restart from 0 on every `IDLE -> ACTIVE`
  activation (and clear on `cmdq.ctrl.abort`/`soft_reset`), so software must accumulate
  across activations. The Linux kernel driver samples around doorbell/reset writes and
  wait/poll boundaries to maintain cumulative per-core totals across deferred batches.
- For cumulative totals that survive `soft_reset`/`abort`/activation boundaries, use the info bank's
  monotonic `total_busy_cycles_lo/hi` (`0xEC`/`0xF0`) and `total_stall_cycles_lo/hi` (`0xF4`/`0xF8`)
  CSRs instead of accumulating per-activation `perf_*` deltas in software; check
  `info.hw_info.MONOTONIC_TELEMETRY` (`0xDC` bit 1) before relying on them.

### 5.5 `CommandRing v2` flow

Hardware prefetches 64B descriptors (`HWTileDesc`, `common.py:1879`: `16 × uint32`) from a circular ring
and dispatches them back-to-back with a two-cycle inter-tile gap — including while earlier tiles are
still executing. Descriptor word 15 carries `addr_space_cfg`, including the 4-bit opcode
(`DescOpcode`, `common.py:405`):

| Opcode | Name | Behaviour |
|---:|---|---|
| `0x0` | `TILE` | Execute a standard operator descriptor |
| `0x1` | `OP_SET_BASE` | `BASE_REG[w15[27:25]] = {w2, w1}` in one cycle + cache invalidate; `cfg_err` for space `7` |
| `0x2` | `OP_NOP_FENCE` | No-op barrier: advance `rptr`, honour `IRQ_FENCE` |
| `0x3..0xF` | — | Halt with `cfg_err` |

`w15[24]` (`IRQ_FENCE`) makes completion of that descriptor increment `completed_seq` and set
`irq_status.fence_done`, but only after `wr_done` (writes drained, across `cd_npu → cd_sys` when
asynchronous).

```python
# Pseudocode over the cmdq bank; `tile_desc(...)` stands for a fully populated HWTileDesc.
ring = alloc_aligned(64 * (1 << ring_order), align=64)   # 64B-aligned, DMA-visible
descs = [
    HWTileDesc.make_set_base(AddrSpaceID.WEIGHTS, weights_pa),
    HWTileDesc.make_set_base(AddrSpaceID.INPUT,   input_pa),
    tile_desc(..., irq_fence=0),
    tile_desc(..., irq_fence=0),
    HWTileDesc.make_nop_fence(irq_fence=1),              # fence at the end of the batch
]
write_ring(ring, descs)
sync_for_device(ring, len(descs) * 64)                   # flush D$ (+ L2) before the doorbell

cmdq.write(0xC0, ring_pa & 0xFFFFFFFF)                    # ring_base_lo
cmdq.write(0xC4, ring_pa >> 32)                           # ring_base_hi
cmdq.write(0xC8, ring_order)                              # 5..16
cmdq.write(0xCC, len(descs))                              # wptr doorbell (monotonic)

while cmdq.read(0xD4) < target_fence_seq:                 # completed_seq
    if cmdq.read(0xBC) & (1 << 2):
        raise RingHalt(cmdq.read(0xD8))                   # err + err_idx
```

Operational rules:
- Advance `wptr` monotonically; never rewrite it backwards. `rptr` is hardware-owned.
- Keep `wptr - rptr ≤ 2^ring_order`, otherwise the ring halts with `cfg_err`.
- Prefer one fence descriptor per batch over per-tile fences: each fence waits for write drain and
  therefore serialises.
- `cmdq.ctrl.abort` is the recovery path: it drains in-flight DMA reads, zeroes the pointers and clears
  latched errors; `engine.ctrl.soft_reset` does the same plus engine counters/caches.

### 5.6 Interrupts (W1C)

`core.irq = (irq_status & irq_enable) != 0` — a level, so it works with `LitePCIeMSI`, the VexRiscv CSR
IRQ controller and Linux `generic-uio`. `irq_status` is write-1-to-clear, and hardware set wins over a
simultaneous software clear, so no event is lost (`build_w1c_irq_logic`, `core/csr_defs.py:276`).

- Clear by writing the observed bit back: `write(0xA4, 1 << 0)` for fence, `1 << 1` for error halt.
- On error, read `status`/`cmdq.status`, then `err_idx`, then clear.
- The registers exist in every build; `with_irq=True` only connects the signal to `soc.irq`. PCIe targets
  additionally insert `MSIPulseRearmAdapter` (`soc/pcie_bridge.py`) to convert the level into an MSI
  pulse and re-arm it.

### 5.7 `BASE_REG` and address spaces

The eight 64-bit `BASE_REG[0..7]` registers map logical `AddrSpaceID`s (`common.py:393`) to physical
bases, so descriptors carry 32-bit offsets instead of 48-bit addresses:

| ID | Space | Typical use |
|---:|---|---|
| `0` | `RAW` | Raw physical offsets; resets to `0` (backwards-compatible) |
| `1` | `WEIGHTS` | Resident weights and parameter tables |
| `2` | `ARENA` | Dynamic activation scratch arena |
| `3` | `INPUT` | Primary input buffer |
| `4` | `OUTPUT` | Primary output buffer |
| `5` | `AUX_KV` | Persistent auxiliary / KV state |
| `6` | `LUT` | Lookup tables / auxiliary parameters |
| `7` | `ONCHIP` | On-chip Block RAM scratchpad (bypasses DRAM) |

Spaces are selected per operand in `addr_space_cfg` (CSR `0x5C` for single-tile, `w15` for ring
descriptors). `OP_SET_BASE` descriptors can update spaces `0..6` inline; space `7` is rejected with
`cfg_err` because the on-chip arena has no physical base.

### 5.8 On-chip arena

`--onchip-arena-kb N` (or `onchip_arena_kb=`) instantiates a synchronous Block-RAM
`OnChipArenaScratchpad` next to `TensorDMA`:

- `N = 0` synthesizes no BRAM; any descriptor targeting space `7` then fails with `dma_err`.
- Size is reported in `cmdq.status[31:16]` (`onchip_kb`) and `topology_info[31:21]`.
- The compiler packs the highest-traffic pure-HW tensors into the arena while capacity allows
  (`compiler/passes/arena_plan.py` static arena planner), marking them `AddrSpaceID.ONCHIP`;
  everything else stays in DRAM. Pure-HW `TILE_BLOCKED` roots are also ONCHIP-eligible: their
  v6 descriptor uses the `ONCHIP` storage-layout kind while tile-blocked physical semantics stay
  encoded in `OpRecord.layer_flags`, spans, and offsets (the loader-rejected `TILED_BLOCKED`
  layout kind is never emitted). Pure all-ONCHIP and all-DDR graphs keep the canonical 6-slot
  plan (slot 4 exclusively ONCHIP or exclusively DDR) and the plan header
  `total_arena_bytes` reports lowered DDR arena bytes separately from the ONCHIP slot 4 size.
  When a graph mixes eligible pure-HW roots with non-pure / CPU-fallback / capacity-excluded roots
  (or host IM2COL scratch), `compiler/layout_normalize.py` emits a 7-slot mixed plan: slot 4
  (`ARENA`) carries the single exclusive ONCHIP slot and slot 6 (`BUFFER_SLOT_ARENA_DDR`,
  owner `ARENA`, same logical space 2) carries the single DDR arena sibling. No slot mixes ONCHIP
  and non-ONCHIP layouts and at most one slot is ONCHIP; final-plan validation rejects mixed-slot
  or multiple-ONCHIP layouts deterministically (`test/test_mixed_onchip_slot_fallback.py`).
- A package whose v6 header `hw_geometry.onchip_arena_bytes` does not match the synthesized arena
  is rejected with `LITENPU_ERR_HW_CAPS_MISMATCH`; admission also rejects a plan whose
  `total_onchip_bytes` exceeds synthesized capacity with `LITENPU_ERR_ARENA_TOO_SMALL`.
- On the software side the arena is a distinct pointer tag (`LITENPU_ONCHIP_VIRT_BASE` in
  `software/include/litenpu_hal.h`, retained production ABI/HAL header), translated to
  `(space_id = 7, 32-bit offset)` in `w15`. No DMA address word ever carries an "on-chip" address bit.
- Phase 5 runtime ONCHIP handling maps the single all-ONCHIP slot to `SPACE_ONCHIP (7)` and
  allocates it per core through the cumulative ONCHIP bump arena with per-context affinity,
  space-7 binding/pinning (no `BASE_REG`/`OP_SET_BASE`), and core-reset/workspace-destroy reclaim.
  In mixed 7-slot plans slot 4 maps to space 7 (ONCHIP BO) while slot 6 maps to host-accessible
  DDR `ARENA` (space 2 BO), so each slot still has exactly one binding space. This is the runtime
  B-06 single-slot-space invariant: mixed ONCHIP+DDR spans in one slot, multiple ONCHIP slots,
  multiple non-ONCHIP arena slots, and model-owned ONCHIP slots are rejected deterministically at
  model load (`LITENPU_ERR_UNSUPPORTED_OP`); slots accessed by non-`COMPUTE_HW` CPU/layout steps
  are demoted to canonical host-accessible DDR space (pure in-place `FLATTEN_RESHAPE` alias steps
  are no-ops and do not demote); hole reuse is high-water only (non-LIFO). The demo
  `mlp_gemm_chain` binds its ONCHIP intermediate BO to space 7 (`LITENPU_SPACE_ONCHIP`) and checks
  every `litenpu_binding_set_bo` result. Kernel ONCHIP space-7 binding/UAPI is not implemented by
  and remains unclaimed. See
  [`api_software.md`](api_software.md#811-bare-metal-static-capacity-formula-and-worst-case-worksheet-phase-5).

---

## 6. Build artifacts contract

`add_litenpu()` writes SoC constants, LiteX writes them into `<soc-dir>/csr.csv`, and
`deploy/build_hw.py` copies them into `hw_manifest.json`. Downstream code reads those files only.

### 6.1 `csr.csv` constants

| Constant (lowercase in `csr.csv`) | Source | Meaning |
|---|---|---|
| `<name>_dma_axi` / `_dma_native` / `_dma_wishbone` | `integration.py:1276` | Selected backend marker (value `None`) |
| `<name>_hw_abi_version` | `cfg.abi_version` | HW ABI (`3`) |
| `<name>_tile_m` / `_tile_n` / `_tile_k` | `cfg` | Tile geometry |
| `<name>_simd_k` / `_lanes_n` | `cfg` | Array shape |
| `<name>_dma_bus_width` | `cfg` | DMA width in bits |
| `<name>_num_engines` | `cfg` | Engines per config |
| `<name>_dtype_mask` / `_feature_mask` | `cfg` | Capability masks |
| `<name>_features_expr` | `cfg.features_expr` | Canonical expression (`"VIT"`, `"POINTWISE+SPATIAL2D+LOWBIT"`) |
| `<name>_cmdq_depth` / `_max_ring_order` | engine / config | Prefetch depth, max ring order |
| `<name>_sp_linebuf_bytes` / `_pw_chunk_bytes` | `cfg` | Sub-engine buffer budgets |
| `<name>_norm_max_row_bytes` / `_resize_max_pixel_bytes` | `cfg` | Norm / resize buffers |
| `<name>_onchip_arena_bytes` / `_onchip_arena_kb` | `cfg` | On-chip arena size |
| `<name>_phys_addr_bits` | `cfg.phys_addr_width` | DMA address width |
| `<name>_mem_is_device_local` | `cfg` | `0`/`1` |
| `<name>_vram_bytes_lo` / `_hi` | `cfg` | Physical memory capacity |
| `<name>_dma_phys_offset_lo` / `_hi` | `cfg` | CPU→DMA offset |
| `<name>_clock_domain` / `_npu_clk_freq` | `add_litenpu()` | Engine domain and reported frequency |
| `litenpu_num_cores` | target | Number of instantiated cores (target-owned) |
| `litenpu_jtag_cable` | `add_litenpu_jtag_cable()` | `openFPGALoader` cable name |

### 6.2 `hw_manifest.json`

Written by `deploy/build_hw.py` (and emitted identically by `deploy/bundle.py`). Top level:
`version`, `output_dir`, `soc_dir`, `platform_name`, `device`, `sys_clk_freq`, `npu_clk_freq`,
`clock_domain`, `dma_mode`, `main_ram_base`, `main_ram_size`, `jtag_cable`, plus:

- `hw_config`: the 23 `HardwareConfig` dataclass fields in dataclass order, emitted by
  `serialize_hw_config_manifest()` from the unique `HW_CONFIG_MANIFEST_KEYS` mapping: `abi_version`,
  `tile_m`, `tile_n`, `tile_k`, `simd_k`, `lanes_n`, `dma_bus_width`, `num_engines`, `features`
  (canonical `features_expr` string, e.g. `"CNN"` / `"POINTWISE+SPATIAL2D+LOWBIT"`),
  `supported_dtypes` (ordered dtype-name list, e.g. `["INT8", "UINT8"]`), `sp_linebuf_bytes`,
  `pw_chunk_bytes`, `onchip_arena_bytes`, `phys_addr_width`, `mem_is_device_local`, `vram_bytes`,
  `dma_phys_offset`, `cmdq_fifo_depth`, `max_ring_order`, `w4_dsp_lanes` (`"auto"` or integer),
  `small_ram_style`, `norm_max_row_bytes`, `resize_max_pixel_bytes`. New manifests emit no legacy
  extra keys (`feature_mask`, `dtype_mask`, `onchip_arena_kb`, `vram_bytes_lo/hi`,
  `dma_phys_offset_lo/hi`).
- `files`: `csr_csv`, `bitstream`, `spi_bitstream`, `bios_bin`, `boot_rom_bin` (production PCIe boot
  ROM when built/present under `software/pcie_boot_rom/`).

`load_hw_config_from_dir()` is driven by the same `HW_CONFIG_MANIFEST_KEYS` mapping. Missing fields
fall back to `csr.csv` constants then `HardwareConfig` defaults; legacy manifest keys (`feature_mask`,
`dtype_mask`, `onchip_arena_kb`, `vram_bytes_lo/hi`, `dma_phys_offset_lo/hi`) and legacy `csr.csv`
constants keep their prior precedence (e.g. `feature_mask` ahead of `features` when both exist);
unknown `hw_config` keys are ignored; malformed values raise via the explicit field converters /
`HardwareConfig.__post_init__` / `validate()` instead of silently selecting a wrong default. Flat
manifests (`tile_m` at top level) remain accepted. `bench/run_hw_test.py` capability preflight derives
expected feature/dtype masks from the canonical `features`/`supported_dtypes` keys or legacy
`feature_mask`/`dtype_mask` keys.

### 6.3 Consumers

| Consumer | Reads | Entry point |
|---|---|---|
| Compiler | `csr.csv` / `hw_manifest.json` | `compiler/cli.py --hw-dir <dir>` → `load_hw_config_from_dir()` |
| Bare-metal demo / firmware | generated `csr.h` / `soc.h` (`LITENPU_*` macros) | `demo/baremetal/` (`driver/` public API over `baremetal://`) |
| Board hardware builder | target `--output-dir`, then `csr.csv` + `build_info.json` | `deploy/build_hw.py --target`/`--soc-dir` |
| Bundle generator | `hw_manifest.json` + package | `deploy/bundle.py` |
| Bench / transport | `hw_manifest.json`, `csr.csv` constants (`jtag_cable`, `xadc_hwmon_*`) | `bench/run_hw_test.py`, `deploy/transport.py` |
| Kernel driver | BAR0 map + `csr.csv` offsets | `driver/kernel/bus/npu_pci.c` |
| Production PCIe boot ROM | generated CSR/memory headers | `software/pcie_boot_rom/` (archived as `pcie_boot_rom.bin`) |

> **Clean-build note:** bitstreams and
> `.pkg.bin` packages built before Phase 3B are not compatible with this tree; rebuild them from the
> current source. In the current tree packages are v6-only: v4/v5/unknown ABI versions reject before payload parsing with
> `LITENPU_ERR_BAD_ABI` (no legacy v5 header/reader acceptance). Retained production
> `software/` assets are `software/include/litenpu_abi.h`, `software/include/litenpu_hal.h`, and
> `software/pcie_boot_rom/`; the `litenpu.software` package exposes only `get_include_dir()` and
> `get_boot_rom_dir()`. Device URIs are canonical: `npu://` (Linux), `baremetal://` (bare-metal),
> and test-only opt-in `mock://`.

> **Hard rule:** `compiler/`, `core/`, `frontend/`, `soc/`, `software/`, `driver/`, `demo/`, `deploy/`,
> `bench/` and `test/` never import a `targets/` module. Targets may import each other and
> `litenpu.soc`. `test/test_soc_u7.py` statically enforces this for `import`,
> `from … import`, `importlib.import_module` and `spec_from_file_location`.

```sh
source env.sh          # Python env, toolchain paths, optional .env.local
# Vivado is either on PATH already or exported via LITEX_ENV_VIVADO:
#   . "${LITEX_ENV_VIVADO}/settings64.sh"

# 1) Bitstream + BIOS (+ optional production boot ROM) + hw_manifest.json
python3 deploy/build_hw.py --target "${TARGET:-targets/xc7k70t_litenpu_baremetal.py}" \
  --features CNN --output-dir build/hw_bundle

# 2) Compile a model for exactly that bitstream
python3 compiler/cli.py --model build/model_int8_qdq.onnx \
  --hw-dir build/hw_bundle --output build/model.pkg.bin

# 3) Package bitstream + metadata + model into a production deployment bundle
python3 deploy/bundle.py --hw-dir build/hw_bundle \
  --model build/model.pkg.bin --output-dir build/deploy_bundle
```

---

## 7. Bus paths, multi-core and asynchronous `cd_npu`

### 7.1 Choosing a DMA path

| Path | When | Wiring the target still owns |
|---|---|---|
| **LiteDRAM NativePort** (`native`) | Any SoC with `soc.sdram`; the recommended production path (128-bit @ 100 MHz ≈ 1.35 GiB/s measured on the reference XC7K70T build) | Nothing for DMA — ports are requested internally. Cache policy: NativePort bypasses the CPU D-Cache and the Wishbone L2; flush at graph boundaries |
| **AXI4** (`axi`) | Zynq PS DDR, PL DDR via MIG, or any AXI interconnect | `core.m_axi` → pads/interconnect, address width, cache/`AxPROT` policy, coherency (`mem_is_device_local`), `vram_bytes` |
| **Wishbone** (`wishbone`) | Small demos, no DRAM controller | Nothing for DMA (two masters added); expect tens of MiB/s and a clamped `simd_k` |
| **PCIe** | Host-controlled card: `native` DMA inside the device plus `VRAMDMABridge` for host↔device copies | `LitePCIe` endpoint, MSI mapping (`MSIPulseRearmAdapter`), BAR0 CSR map (`litenpu_pcie_csr_map()`), host-side cache/IOMMU policy |

Never route tensor traffic only through the 32-bit CSR/Wishbone fabric: the CSR slave is a control path
(single-beat writes), not a bulk data path.

### 7.2 Multi-core

`add_litenpu()` has no core-count argument; a target instantiates N cores and publishes the count:

```python
self.litenpu_cores = []
for idx in range(num_cores):                       # 1..8 in the reference targets
    core_name = "litenpu" if idx == 0 else f"litenpu{idx}"
    core = add_litenpu(self, name=core_name, mode=litenpu_mode, features=features, ...)
    self.litenpu_cores.append(core)
self.litenpu = self.litenpu_cores[0]
self.add_constant("LITENPU_NUM_CORES", num_cores)
```

- Each core is fully independent: its own CSR banks, ring, DMA ports and interrupt.
- Register the CSR banks so offsets stay predictable. PCIe targets use
  `litenpu_pcie_csr_map(board_gpio=...)` (`soc/board.py:114`), which pins core 0 at slot 4
  (`0x2000`) and cores 1..7 from slot 16 (`0x8000`) with a `0x800` stride.
- AXI targets export one `m_axi_dmaN` port and one IRQ per core.
- Area and memory bandwidth scale with core count; a shared DRAM path becomes the limit quickly.

### 7.3 Asynchronous engine clock (`cd_npu`)

Pass `clock_domain="npu"` (or any name) plus `npu_clk_freq=...` and let `add_litenpu()` build the
bridge:

- The engine + DMA are renamed into that domain; `LiteNPUCore.engine` becomes `_EngineCDCBridge`
  (`soc/integration.py::_EngineCDCBridge`) with a byte-identical CSR map at `0x00..0xF8` (`engine` `0x00..0xB4`,
  `cmdq` `0xB8..0xD8`, `info` `0xDC..0xF8`; the legacy `0x00..0xD8` region is unchanged).
- `wptr`, ring base/order, `BASE_REG`, timeout and tile config are forwarded tear-free in one
  handshake (hold registers + toggle synchroniser) and may be updated **while** descriptors execute.
- `rptr`, `completed_seq`, `err_idx`, queue status and telemetry come back the same way, with
  `fence_done`/`err_halt` pulsed on the exact `cd_sys` edge that updates the status counters.
- New snapshot fields `snap_wptr_hold` -> `sys_perf_wptr` and the 64-bit total counters
  (`snap_total_busy_lo/hi_hold`, `snap_total_stall_lo/hi_hold` -> `sys_total_busy_lo/hi`,
  `sys_total_stall_lo/hi`) use the same no-retiming holds and sys capture edge so the async core
  exposes identical offsets and monotonic lifetime telemetry.
- `soft_reset`/`abort` wait for in-flight NativePort reads (and write-FIFO drain) before releasing
  `busy`, so you cannot observe a half-drained ring.
- The target must generate the clock and a CDC-safe reset, and add false-path constraints between
  `cd_sys` and `cd_npu` (see the `_CRG` in the reference targets). Wishbone mode is rejected for
  asynchronous operation; AXI and NativePort are accepted.

---

## 8. Reference resource / throughput

**Reference example results only** — one full-SoC XC7K70T build at 100 MHz with a 16×16×16 tile,
`SIMD_K=8`, `LANES_N=8`, external DDR. Counts include CPU, DDR controller/PHY and other SoC logic, and
are percentages of that device's 41,000 LUTs / 240 DSP48E1s. They show the cost of adding feature
coverage to one complete system; they are not reusable per-block costs and will differ on another
board, tile geometry, FPGA family or tool version.

| Preset (`--features`) | Mask | Slice LUTs | DSP48E1 | FFs | BRAM36 / 18 | Peak array rate @100 MHz |
|---|---:|---:|---:|---:|---:|---:|
| `CORE_BASE` | `0x00` | 13,325 (32.5%) | 116 (48.3%) | 7,143 | 11 / 8 | 12.8 GOPS INT8 |
| `CNN` (default) | `0x03` | 22,901 (55.9%) | 157 (65.4%) | 10,650 | 11 / 8 | 12.8 GOPS INT8 |
| `SEQ_TF` | `0x05` | 25,577 (62.4%) | 171 (71.3%) | 11,140 | 15 / 9 | 12.8 GOPS INT8 |
| `VIT` | `0x07` | 29,250 (71.3%) | 189 (78.8%) | 12,801 | 15 / 9 | 12.8 GOPS INT8 |
| `CNN+LOWBIT` | `0x0B` | 29,498 (72.0%) | 195 (81.3%) | 13,002 | 11 / 8 | up to 25.6 GOPS W4A8 |
| `FULL` | `0x0F` | 35,054 (85.5%) | 227 (94.6%) | 14,598 | 15 / 9 | up to 25.6 GOPS W4A8 |

Throughput convention: one MAC = two integer operations. The reference array (`SIMD_K=8`,
`LANES_N=8`) does 64 MAC/cycle → **12.8 GOPS INT8 at 100 MHz**; the `LOWBIT` W4A8 path does
128 MAC/cycle → **25.6 GOPS** theoretical. These are compute-array peaks excluding dispatch, DMA
stalls, padding and CPU fallback. One separately timed `FULL` build on the reference board closed at
133.33 MHz with 206 DSP48E1 (≈34.13 GOPS W4A8 peak) — again a reference result, not a prediction.

Approximate `CORE_BASE` → preset deltas for the same builds are +9,576 LUTs / +41 DSPs (`CNN`),
+12,252 / +55 (`SEQ_TF`), +15,925 / +73 (`VIT`), +16,173 / +79 (`CNN+LOWBIT`) and +21,729 / +111
(`FULL`). Optional-engine costs are not strictly additive because they share the DMA, epilogue and
control fabric; treat these as configuration-specific differences, not reusable per-block costs. As
a first-order whole-SoC area ratio (array peak ÷ SoC LUTs/DSPs, not a measured efficiency), the
builds range from 0.44 to 0.96 GOPS/k LUT and 0.068 to 0.131 GOPS/DSP. The analytical throughput
model, tile-padding utilisation and measured end-to-end speedups are in
[`performance_estimation.md`](performance_estimation.md).

---

## 9. Pitfalls and constraints

1. **32-bit CSR is mandatory.** `add_litenpu()` raises if `soc.csr.data_width != 32`, because the
   `cmdq.wptr` doorbell and every config word must be written atomically; 8-bit subword writes could
   tear a pointer.
2. **Use dedicated DRAM ports for tensor DMA.** NativePort read + write ports are requested for you;
   do not additionally route tensors over the 32-bit CSR/Wishbone fabric (~tens of MiB/s).
3. **Cache maintenance happens at graph boundaries only.** Use `litenpu_bo_sync()` /
   `litenpu_bo_sync_range()` when ownership changes between CPU and device. The bare-metal backend
   (`bm_mem_sync64()` in `driver/backends/backend_baremetal.c`) computes the exact clipped range and
   performs D-cache clean/invalidate using true range APIs when `<system.h>` advertises
   `HAS_*_CPU_DCACHE_RANGE`, otherwise falling back to full `flush_cpu_dcache()`; optional L2
   maintenance runs only when `CONFIG_L2_SIZE > 0` (`flush_l2_cache_range()` when advertised, else
   `flush_l2_cache()`), followed by the memory fence; `NULL`/zero-size performs no cache call. The
   reference LiteX VexRiscv exposes no range D-cache APIs, so those builds use the full-flush
   fallback. Never flush inside a tile loop, and never assume the DMA is coherent with CPU caches.
   Reference targets build DLL/DDR SoCs with `l2_size=0` precisely to avoid flush cost.
4. **`m_axi` wiring is the target's job.** `add_litenpu(mode="axi")` creates or accepts the interface
   and stops there: pads/interconnect, `AxPROT`/cache policy, IOMMU or cache-coherent HP ports, and the
   `vram_bytes`/`mem_is_device_local` mapping are target decisions.
5. **`simd_k` is silently clamped** to `dma_bus_width // 8`. A 32-bit Wishbone bus gives `simd_k=4`, and
   weight packing depends on `simd_k`, so always compile against this target's `csr.csv`.
6. **Never edit generated files.** Change Python targets and re-elaborate; `csr.csv`, `soc.json`,
   `*.v`, `*.xdc`, `csr.h` are outputs.
7. **`--features` must match at compile time.** Compiling with `--features FULL` and programming a
   `CNN` bitstream produces a package rejected at load (`LITENPU_ERR_HW_CAPS_MISMATCH`), not a partial
   run.
8. **Keep tile dimensions small.** `CAPS1` carries 8-bit tile fields, and CPU fallback/software-HAL
   buffers are sized by `LITENPU_MAX_TILE_DIM` (64). Treat 64 as the practical ceiling.
9. **Respect ring discipline.** Monotonic `wptr`, `wptr - rptr ≤ 2^ring_order`, fences only at batch
   ends. Overflow or a bad `ring_order` halts with `cfg_err` and requires `abort`.
10. **Alignment.** Tensors, weights, epilogue tables and ring descriptors are 64B-aligned
    (`LITENPU_ALIGN_BYTES`); packages and arenas must be 64B-aligned or `litenpu_pkg_load` returns
    `LITENPU_ERR_ALIGNMENT`. The descriptor `operand.align` field is metadata-only (computed and
    reported by the generated evaluator, not enforced as a runtime constraint).
11. **On-chip arena is not an address bit.** Select space `7` via `addr_space_cfg`/`w15`; the C runtime
    tags such pointers with `LITENPU_ONCHIP_VIRT_BASE`. Space `7` is rejected in `OP_SET_BASE`.
12. **Interrupts are level + W1C.** Clear the bit you serviced; do not disable `irq_enable` as a
    substitute for clearing, or the next event is lost.
13. **Board contract helpers are not optional.** Call `add_litenpu_jtag_cable()` and, when a System
    Monitor exists, `add_litenpu_sysmon_constants()`; PCIe targets must also use
    `litenpu_pcie_csr_map()`. `test/test_targets_contract.py` elaborates every target and checks the
    resulting artifacts.

---

## 10. HBM Parameterization Audit & Future Target-Local Bring-Up Checklist

**Status:** **`NOT_YET_IMPLEMENTED / FUTURE_TARGET_LOCAL`** — no HBM board target, HBM IP wrapper, or
HBM silicon validation exists in this tree. The read-only Stage PF4 (`L5.1`) audit
(`test/test_pf4_l5_1_hbm_parameterization_audit.py`) verifies what the generic RTL, SoC bridges, and
driver/UAPI already parameterize cleanly for future multi-channel / HBM targets, and records the
remaining architectural boundaries honestly.

### 10.1 Motivation: Live Single-Channel DDR4 Saturation (RK-XCKU5P Build-B)

Live silicon measurements on AliExpress RK-XCKU5P (`XCKU5P-FFVB676-2-I`, single 32-bit DDR4 MIG
channel, `2048 MiB`, `256-bit` AXI, 2× `FULL` cores @ `200 MHz` NPU / `100 MHz` sys,
`hw_config_id=0xa8404980`, PCIe Gen3 x1 downgraded link) running Qwen3.5-0.8B (`P32`: 32 prompt +
32 generated tokens, 96 fused islands, 186 offloaded W4A8 projections) demonstrate why multi-channel
or HBM bandwidth is the next scaling lever:

| Build-B run (`qwen35_base`, `bs32`, `P32`) | Mean HW cycles/run | DMA stall ratio | TTFT (median) | Decode (median) | PCIe H2C bytes/run |
|---|---:|---:|---:|---:|---:|
| `1-core` (`buildB_base_1c_bs32_P32`) | 614.8M | **39.43%** (`~39.4%`) | 644.99 ms (`49.61 tok/s`) | 140.42 ms/tok (`7.12 tok/s`) | 38.2 MB |
| `2-core` (`buildB_base_2c_bs32_P32`) | 1,219.3M | **68.85%** (`~68.8%–68.9%`) | 831.15 ms (`38.50 tok/s`) | 147.20 ms/tok (`6.79 tok/s`) | 50.8 MB (+33%) |

Once Build-B's pipelined DMA issue, contiguous cross-row coalescing, and triple-buffered K-prefetch
cut single-core DMA stalls from `73.04%` (Build-0) and `62.63%` (Build-A) down to `39.43%`, one core
already approaches the streaming ceiling of a single 32-bit DDR4 channel; activating the second core
pushes per-core stall ratio to `68.85%` (`68.74%` on `pf1_full_2c`) and regresses end-to-end
throughput.

### 10.2 Verified Generic Parameterization & Honest Boundaries

| Pillar | Verified Ready (Read-Only Audit) | Honest Boundaries / Current Gaps |
|---|---|---|
| **1. AXI4 Address Width (`32..64-bit`)** | `TensorDMAAXI` (`frontend/dma.py`), `LiteNPUAXIClockDomainCrossing` (`soc/integration.py`), `TileEngine`, `CommandRingCSR`, and `HardwareConfig` elaborate cleanly across `phys_addr_width ∈ {32, 36, 40, 48, 64}` at `data_width=256` with zero 32-bit address truncation, 4 KiB burst splitting (`128` beats/page, `AxLEN <= 127`), 64-bit `BASE_REG[0..7]` / `ring_base` / `vram_bytes` CSRs, and verified sync-read BRAM FIFOs (`async_read=False`). | Per-`TILE` descriptor operand fields (`in_base`, `weight_base`, `epi_base`, `out_base`, `in2_base`, `in2_stride`) are 32-bit offsets relative to 64-bit `BASE_REG[space]` (a single `BASE_REG` window spans `4 GiB`; larger spans rebase via `OP_SET_BASE`). `TensorDMAAXI` emits single-ID (`ID=0`) AXI4 bursts (`<= 256` beats), whereas HBM2 pseudo-channels use AXI3 (`<= 16` beats), requiring a target-local AXI4→AXI3 converter. `dma_phys_offset` is a 64-bit SoC/manifest constant, not a live MMIO CSR. |
| **2. PCIe Bridge + Width Conversion** | `VRAMDMAAXIBridge` (`soc/pcie_bridge.py`) enforces the fixed `128-bit` (16 B alignment) PCIe DMA contract with full 64-bit `h2c`/`c2h` base CSRs (`address_width` `32..64`) and sync-read BRAM FIFOs, bridging cleanly to `256-bit` memory fabrics via `AXIUpConverter(merge_bursts=True)`. | `h2c_length`/`c2h_length` are 32-bit per-batch CSRs (kernel `npu_pci.c` already chunks multi-GiB transfers into `256 MiB` windows). A single host bridge must connect through an HBM lateral switch or target-local multi-PC ingress demux on multi-channel HBM boards. |
| **3. `>4 GiB` BO & 64-Bit Software/UAPI** | Public C11 API (`litenpu.h`, `litenpu_hw_info.h`), kernel UAPI v4 (`driver/kernel/include/uapi/litenpu.h`), freestanding `litenpu_reloc_binding.h` (`OP_SET_BASE` width64), `npu_mem.c` pool allocator, `npu_pci.c` H2C/C2H 64-bit CSR programming, and `mock://` sparse slabs preserve full `uint64_t` sizes/offsets/addresses (`>4 GiB` / `8 GiB` verified by C99 probe with zero wrap). | `spec/plan_contract.json` caps a single `.pkg.bin` `CONSTANTS` section at `2 GiB` (`max_constants_bytes`), and `litenpu_io_info_t.arena_offset`/`byte_size` are `uint32_t` (`>4 GiB` workloads span multiple BOs/packages/contexts). Kernel `npu_pci.c` manages one contiguous VRAM pool with no per-HBM-pseudo-channel partitioning or affinity API. Real silicon `>4 GiB` BO DMA is untested (RK-XCKU5P has 2 GiB DDR4). |
| **4. Generic-Layer Purity** | `core/`, `frontend/`, `compiler/`, `driver/common/`, and `adapters/` contain zero board-name, HBM, Xilinx MIG, UltraScale, or 7-Series hardcoded conditionals (and `TensorDMAAXI` has zero `LiteDRAM` references). | Keep all vendor HBM IP, AXI4→AXI3 protocol conversion, SLR floorplanning, and multi-PC channel routing strictly inside future `targets/<board>_hbm*.py` modules. |

### 10.3 Future Target-Local HBM Bring-Up Gate Checklist (`NOT_YET_IMPLEMENTED / FUTURE_TARGET_LOCAL`)

Every item below is **future target-local work** and is **not implemented or claimed** today:

1. **Target-local `256-bit` AXI4→AXI3 HBM pseudo-channel adapter (`targets/`)** — status: `NOT_YET_IMPLEMENTED / FUTURE_TARGET_LOCAL`. Instantiate vendor HBM2/HBM2E IP + per-PC AXI4-to-AXI3 burst splitters (`AxLEN <= 15` / `<= 16` beats per transaction), APB initialization/calibration, and `LiteNPUAXIClockDomainCrossing` (`bram_fifo=True`, `async_read=False`).
2. **Per-core multi-channel HBM port assignment (`targets/`)** — status: `NOT_YET_IMPLEMENTED / FUTURE_TARGET_LOCAL`. Wire each `LiteNPUCore`'s `256-bit` `m_axi` to an independent HBM pseudo-channel (or dedicated weight/activation PC pair) so `2..N` cores scale without sharing one 32-bit DDR channel.
3. **Host PCIe `VRAMDMAAXIBridge` (`128-bit`) → `AXIUpConverter` (`128→256`) → HBM ingress path (`targets/`)** — status: `NOT_YET_IMPLEMENTED / FUTURE_TARGET_LOCAL`. Connect the host DMA bridge into an HBM lateral-switch-capable PC (or target-local router) while preserving 16-byte PCIe alignment and 64-bit `h2c`/`c2h` addressing.
4. **Vivado HBM IP timing, SLR floorplanning, and power/thermal closure** — status: `NOT_YET_IMPLEMENTED / FUTURE_TARGET_LOCAL`. Achieve `WNS >= 0`, `TNS = 0`, clean CDC constraints, and thermal validation on a physical HBM FPGA board.
5. **Real silicon `>4 GiB` BO & multi-channel multi-core scaling verification** — status: `NOT_YET_IMPLEMENTED / FUTURE_TARGET_LOCAL`. Validate `>4 GiB` BO allocation/DMA, `OP_SET_BASE` 64-bit addressing above `0x1_0000_0000`, and multi-core stall reduction on live HBM silicon (plus an ADR-gated driver/UAPI review if NUMA/per-PC BO placement affinity is needed).
