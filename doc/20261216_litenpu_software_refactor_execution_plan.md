# LiteNPU 软件栈重构执行计划（分阶段 Agent 任务与验收编排）

- **Date**: 2026-12-16
- **Branch / Baseline**: `experimental`（审计基线 `bab8e47` "MF01-MF02 fixed not verified"、`910a8d0` profiling）
- **Status**: 执行计划文档；本文档本身不修改任何生产代码
- **参考材料**:
  - `doc/20261215_litenpu_software_refactor_plan.md`（历史基线；Phase 映射/legacy 假设已被 ADR-0011/0012 与本执行计划修订取代）
  - `doc/20261215_litenpu_software_stack_topology.md`
  - `doc/20261215_multifamily-software-bottleneck-final-report.md`
  - `build/refactor/audit/scheduler_review/scheduler_overlap_review.md`（2026-12-16 运行期调度器与设备侧重叠/双缓冲能力审计；用户已接受其结论）
  - `test/profiling/`、`test/model_matrix/`
- **说明**: `.gitignore` 已改为 scoped 规则：`doc/*` 仍忽略本地日期草稿，但显式反忽略 `doc/ARCHITECTURE.md`、`doc/COMPATIBILITY.md`、`doc/PRODUCTION_INVENTORY.md`、`doc/adr/**` 与本文档。其中 `doc/ARCHITECTURE.md`、`doc/PRODUCTION_INVENTORY.md`、本文档与 ADR `0000`–`0003` 已在提交 `899b0ec` 纳入 Git 跟踪；`doc/COMPATIBILITY.md` 与 `doc/adr/0004-backend-uri-policy.md` 是 Phase 1 新增文档，将在 Phase 1 提交中纳入跟踪；**Phase 2 文档收口已落盘 ADR `0005`–`0012`**（0005–0010 为 Phase 2 契约 ADR，0011–0012 为 Phase 3 契约 ADR 且已提前落盘供 Phase 3A 冻结/验证），并修订 ADR `0003`/`0004`/`0007`/`0010`/`0012`；旧日期报告继续本地忽略；另已将本地 harness 配置 `opencode.json` 加入忽略（不删除、不提交）。
- **Phase 修订映射（2026-12-16，ADR-0011/0012）**: 在 Phase 2 与旧 Phase 3 之间新增 **Phase 3 — Tensor/Layout 契约、ExecutionPlan 与 Legacy 硬切换**；旧 Phase 3→4（compiler）、4→5（runtime core）、5→6（adapter）、6→7（kernel/backend/bare-metal）、7→8（observability/最终验收与硬件验收）。所有 `V-STATIC-Pn`/`V-SIM-Pn` 标签、产物路径 `Pn`、阶段交叉引用与验证矩阵同步重编号。已完成 Phase 0/1/2 的状态事实保留，其中旧的 legacy 隔离/过渡与 v4/v5 兼容陈述均明确标注被 Phase 3 硬切换/单版本 v6 决策取代。**〔执行澄清 E-08 / ADR-0014〕** 在 Phase 7 与 Phase 8 之间新增 **Phase H1/H2/H3 — Minimal RTL Enabler Program（HW-1/HW-2/HW-3）**；Phase 8 编号保持不变，仍为最终离线安装/板级验收阶段。
- **〔增补 A-00〕评审增补（2026-12-16B）**: 本文件经 2026-12-16B 架构评审后追加了一批增补，全部以 **〔增补 A-xx〕** 前缀标记（含 `〔增补 A-xx 修订〕`/`〔增补 A-xx 移交〕` 两种变体），索引见 §0.3 与「附录 A」，可用 `grep -n "〔增补 A-"` 定位全部增补。增补只做三件事：**修正顺序缺陷**（Phase 3 → 3A/3B）、**补可判定的度量**（§5.7）、**补独立验证基准与删除门禁**（§2.9–2.12、§5.8）。**未标记的正文与既有事实陈述保持原样。** 新增阻塞项 B1（权威文档在工作树中缺失、ADR `0005`–`0012` 未落盘）见 §0.2，须先处理；**B1 已在 2026-12-16C 文档收口解除（见 E-05）**。
- **〔执行澄清 E-00〕2026-12-16C 用户裁定与阶段门禁澄清（A-25 允许的阶段任务/出口条件措辞调整；不改变 §1.3 冻结契约语义）**: 以下为 2026-12-16C 用户/ORCH 接受的决定，适用于本文档相关阶段任务、门禁与 §5.5/§5.8 命令标签：
  - **E-01 板级测试时点**: Phase 8 之前**不做任何板级测试**（仅仿真/主机测试）；板级 smoke/0-ULP 仅在 Phase 8 `V-HW-FINAL` 执行。原 R2 板级前置门禁由**仿真生产路径 smoke（R2-SIM）**取代：R1 最小垂直切片 + fast sim/host 新 runtime 生产路径 0-ULP，无板卡依赖。A-04/A-10/A-11/A-14 中 R2 板级前置措辞按本澄清理解为 R2-SIM；Phase 8 前任何门禁不得要求板卡；Phase 8 无板卡/工具仍为 `BLOCKED`，不得视作 PASS。
  - **E-02 Legacy 与 v6 分阶段边界**: Phase 3B 删除 legacy LXSL/`software/src`/旧 headers/URI aliases/legacy harness paths（保留 `software/pcie_boot_rom/` 与 `software/include/litenpu_abi.h`/`litenpu_hal.h`）；package ABI v4/v5 接受路径移除 + v6-only parser/emitter 切换移至 **Phase 4**（与完整 v6 compiler+loader 同期落地），Phase 4 出口/测试必须包含 v4/v5 clean-reject 端到端负向测试；Phase 3B **不**删除 v4/v5 接受路径。目标仍为最终 Phase 8 前达成 v6-only（无 v4/v5 兼容接受路径/接受 fixture）。**〔E-09 clean-build〕** 不再承担任何旧 bitstream/旧 package/旧编码兼容义务；Phase 3B 在 A-07 替代路径/验证 green 前提下，删除面同时包括 legacy-only 测试/fixture/兼容 shim/baseline 例外与过时兼容文档；Phase 4 清除 v4/v5 接受路径/旧 reader/fallback 与接受 fixture，仅保留旧版本/未知版本确定性拒绝（`LITENPU_ERR_BAD_ABI`）负向测试。
  - **E-03 Phase 2 契约交付**: Phase 2 冻结公开 opaque `litenpu_context_t` handle typedef + ADR-0007 完整 API shape/thread-safety matrix（完整行为 Phase 5）；A-03 单一真源 spec 生成器（`spec/` + `tools/gen_contracts.py --check` + tamper 反向测试）为 **Phase 2 出口交付物**。**当前状态（2026-12-16C 核对）**：ADR 0005–0012 已落盘；公开/internal header split 与 `compiler/{geometry,capabilities,diagnostics}.py` 契约模块已存在（含 fused-LUT 与 geometry edge 修复）；`spec/capability_geometry.json` + `tools/gen_contracts.py` + 生成物 `compiler/_contract_gen.py`/`driver/include/internal/litenpu_capability_gen.h`/`driver/kernel/include/uapi/litenpu_contract_gen.h` 已落盘且 `python3 tools/gen_contracts.py --check` 退出码 0；公开 `litenpu_context_t` opaque typedef 已加入 `driver/include/litenpu.h`（无公开 context 函数；完整 context API 声明/行为 Phase 5，shape 由 ADR-0007 冻结）；`compiler/diagnostics.py` 已按 ADR-0010 将派生 ratio 从序列化字典/JSON 去除并在 `from_dict` 拒绝（测试守护回归）。**Phase 2 契约测试已全绿（20 tests）**：`test/test_abi_compat.py`（10/10：public header 自包含 C/C++ 编译、ABI 快照、`litenpu_context_t` typedef、`litenpu_linux_init` 移除/自动注册、符号导出、内部头组合、backend ops/profile 契约、当前 v5/v4 package 接受与损坏拒绝、A-03 `--check`/tamper 反向测试）与 `test/test_capability_matrix.py`（10/10：geometry/capabilities/diagnostics/spec/boundaries，含跨语言常量与 RTL 只读对照）均存在并通过（combined 20/20）。**〔E-09 clean-build〕** 上述 v5/v4 接受测试仅为 Phase 2 历史基线，不构成旧版本兼容承诺；Phase 4 移除旧接受路径/reader/fallback/接受 fixture，仅保留旧版本/未知版本确定性拒绝负向测试。**Phase 2 出口复核仅剩验证/文档门禁**；其余为后续阶段工作（Phase 3A v6 schema/validator + v4/v5 clean-reject 负向测试与 layout/plan 契约/R1；Phase 3B legacy 删除；Phase 4 v6-only compiler+loader 切换及接受路径移除；Phase 5 runtime/context；Phase 6 adapter；Phase 7 kernel/backend/UAPI；Phase 8 最终离线安装/板级验收）。
  - **E-04 Phase 2 测试口径**: Phase 2 保留当前 v5 baseline/ABI/corruption 测试；v6 schema/validator + v4/v5 clean-reject 负向测试属 Phase 3A；实际 v6-only 切换属 Phase 4；不保留 v4/v5 接受 fixture。**〔E-09 clean-build〕** Phase 2 的 v5/v4 当前树 baseline 测试仅为历史基线，不构成旧版本兼容承诺；最终仅保留旧版本/未知版本确定性拒绝负向测试，无旧 reader/fallback/接受 fixture。
  - **E-05 B1 阻塞项状态（已解除，保留历史）**: §0.2 B1 记录的文档缺失已处理：Phase 2 文档恢复 `doc/ARCHITECTURE.md`/`doc/COMPATIBILITY.md`/`doc/PRODUCTION_INVENTORY.md`/`doc/adr/0000`–`0004`，并落盘 ADR 0005–0012；Phase 2 出口文档门禁保留（ADR 0005–0012 存在、已跟踪权威文档无 `D` 状态）。初始更新计划备份保留在 `build/refactor/checkpoint/execution_plan_user_update.md`（未覆盖）。
  - **E-06 当前状态记录**: Phase 2 当前树：公开/internal header split、公开 `litenpu_context_t` typedef（尚无公开 context 函数）、`compiler/{geometry,capabilities,diagnostics}.py` 契约模块（含 fused-LUT/geometry edge 修复）、`spec/capability_geometry.json` + `tools/gen_contracts.py`（`--check` 通过）与生成常量头已存在；diagnostics 派生 ratio 已不序列化且 `from_dict` 拒绝；`test/test_abi_compat.py`（10/10）与 `test/test_capability_matrix.py`（10/10）均存在并通过（20/20）；package ABI 当前 v5（v4/v5 接受至 Phase 4 切换）；legacy LXSL/`software/src`/firmware/旧 aliases 仍在直到 Phase 3B；mock 仅 opt-in；`software/pcie_boot_rom/` 保留；无 RTL 修改。Phase 2 出口仅剩验证/文档门禁复核。
- **〔执行澄清 E-07〕2026-12-16 调度器/设备侧重叠能力审计纠偏（A-25：契约语义由 ADR-0011/0013 修订承载；本计划仅调整阶段任务/门禁/澄清记录）**: 用户已接受 `build/refactor/audit/scheduler_review/scheduler_overlap_review.md` 的审计结论，并确认以下事实作为本计划 3A/4/5/7/8 阶段任务与门禁的基线：
  - 冻结 HW ABI v3 每核只有单条 in-order `CommandRing v2`、单 `TileEngine` 一次执行一个 64B `HWTileDesc`、peer 子引擎通过 `DMAStreamMux` 互斥共享单一外部 `TensorDMA`；唯一真实双缓冲是 descriptor 内部 K-tile 固定 Ping-Pong，不是跨 tile/跨 step；多核是独立 `LiteNPUCore` 复制，仅支持软件调度并行。
  - 因此单核内不存在设备侧 step/tile 重叠；A-20/A-23/A-24 的“不同 `engine_id` 并发/`pipe_depth>=2` 跨 tile 流水/依赖重叠率与 cycles 硬门禁”在冻结 ABI v3 不可实现。`engine_id` 保留为执行资源分类/静态互斥，`waits_on`/`access[]` 保留为静态安全与顺序依赖校验（不编码硬件等待位/屏障），`pipe_depth>0` 在 ABI v3 为 capability-gated 确定性拒绝（schema/模拟器 mock-only 可保留）；“重叠率”改名为静态潜在指标/诊断，不得作为 Phase 4/5 硬门禁；mockplan `waves`/多 TILE stage 幂等重放仅是顺序/模拟语义测试，不是硬件重叠证据；多核并行与软件/宿主侧调度器（含 ADR-0013 规定的 context/model 队列、驻留准入、BO pin、cancel/reset/fence）仍然有效。
  - 当前 Phase 3A 工作树（`compiler/plan_schema.py`/`plan_builder.py`/`plan_payload.py`/`layout_normalize.py`、`driver/common/litenpu_layout.c`/`litenpu_plan_validator.c`、`driver/include/internal/litenpu_plan.h`/`litenpu_reloc.h`、`spec/plan_contract.json`、`test/harness/mock_plan_runtime.py`、`test/golden/`、`tools/plan_budget.py` 等）的状态：**实现、测试、lint 与文档已完成并通过独立双验证（`V-STATIC-P3A` PASS、零剩余缺陷；`V-SIM-P3A` 复验 PASS、selected suite 161 tests OK / 0 skips），随本 Phase 3A 提交纳入跟踪**。具体：`compiler/plan_payload.py`/`plan_builder.py`/`layout_normalize.py` 已改为真实 64B `HWTileDesc` 模板 + width32 reloc（无 LPT1 硬件模板），schema/validator 默认对 `pipe_depth>0` 能力门禁返回 `LITENPU_ERR_UNSUPPORTED_OP`，并补齐 `tile_loop` stage 间冲突/copy 映射/模板绑定（active `COMPUTE_HW` loop 必须含至少一个 `TILE` `lag=0` stage，零 stage/无 `TILE` `lag=0` 在 ABI v3 `pipe_depth>0` 门禁前确定性拒绝为 `LITENPU_ERR_BAD_PLAN` schema-first）、总 `template_count`、32/64-bit reloc 校验；C validator/layout primitives 已更新，mockplan/harness 已适配；`tools/check_layers.py` 已加入 `legacy_hardware_template_marker`、`phase3a_dynamic_hook_dispatch`、`layout_primitive_ownership`、`validator_layout_derivation`、`mock_hardware_overlap_claim` 规则，baseline JSON 未变，`check_layers.py` 报告 `PASS findings=224 baselined=224 non_baselined=0`；`gen_contracts --check` PASS；`git diff --check` clean；无 RTL 修改；无 legacy 提前删除。测试已落盘并独立验证通过：`test_reloc_contract.py`（8）、`test_plan_cardinality.py`（9）、`test_hw_geometry_fingerprint.py`（6）、`test_layout_algebra.py`（8）、`test_step_kind_coverage.py`（6）、`test_plan_schedule.py`（22）、`test_tile_pipeline.py`（25）、`test_p3a_boundary_rules.py`（9），以及 golden/oracle 测试（13/13）与 `test/c_fixtures/plan_contract_probe.c`（ABI/compiler 17/17）；独立静态验收报告 `build/refactor/verify/P3A/static/report_r3.md`（PASS、0 remaining defects），独立仿真复验报告 `build/refactor/verify/P3A/sim/report_r2.md`（selected suite 161 tests OK、0 skips；R1/R2-SIM `verify_harness.py --tiers ir,emulator,mockplan --models micro_gemm_odd_m1 --distributions uniform,boundary` fresh 0-ULP PASS，2 samples、24 bytes、0 skips，plan_bytes 5312、templates 3/192B、relocs 12、tiles 3、pipe_depth 0、mock-only labels；plan budget PASS；driver prod/mock builds 与 strict C99 compiles PASS）。**Phase 3A 已完成并随本 Phase 3A 提交纳入跟踪。**
  - 阶段门禁调整：Phase 3A 仍可交付加法契约、R1 串行 mockplan 0-ULP 与 R2-SIM 仿真（无板卡）；Phase 3B 保留 R1 + R2-SIM（H1-H3 不前置）；Phase 4 移除“至少一处 compute/DMA 重叠”和真实模型 `pipe_depth>=2` 硬门禁，保留 v6-only/真实 HWTileDesc+reloc/覆盖率矩阵/静态 waits/冲突闭包/hw_geometry/预算，并加入真实 HWTileDesc C mock backend/CommandRing 0-ULP 门禁；Phase 5 改为 ADR-0013 调度器/多模型驻留/BO pin/cancel/reset/串行 plan executor 测试与可达软件开销/多核/队列/准入指标，`test_plan_schedule.py`/`test_tile_pipeline.py` 保持静态/schema/mock-only + ABI v3 unsupported 负向测试；Phase 7 补 kernel reloc/`GRAPH_CREATE`/`OP_SET_BASE` 绑定解析与 `NPU_BATCH_SPREAD` 实现或移除、kernel/user scheduler 一致性；Phase 8 `V-HW-FINAL` 只验证实际 ABI v3 + H1-H3 生产路径，不宣称不存在的硬件 step/tile 重叠；Phase 8 前无板级测试。
- **〔执行澄清 E-08〕2026-12-16 有限 RTL 使能器计划（ADR-0014）**: 用户显式批准在其余 RTL 仍冻结的前提下，将最小 RTL 使能器 HW-1/HW-2/HW-3 合并进本执行计划（不是全面解除 RTL 冻结；不包含通用多引擎/多队列/step barrier/异步调度器/跨 tile 双缓冲 RTL）：
  - **HW-1（MF-05/06/08，`core/dma_ops.py`/`core/transpose.py`/`core/buffers.py` `OutputWordPacker`/`core/subengine.py`/`core/engine.py` + `frontend/dma.py` 及各后端等，见 ADR-0014 §2）**: byte-masked/partial-word DMA Copy/Write/Concat/Transpose 与 masked/unmasked output packer，消除 32B DMA / `SWAP_MID` / YOLO `CONCAT` / 非对齐 N-tail 输出的 CPU fallback 与额外 segment/sync/submission。
  - **HW-2（MF-09/10/12，`core/pe.py`/`accum.py`/`epilogue.py`/`spatial2d.py`/`unpack.py`/`buffers.py`/`engine.py` 等，见 ADR-0014 §2）**: N/K/M tail masks、small-M/adaptive tile、W4 weight reuse/group overhead 改进，减少大量 padding 膨胀与权重/header reload 开销；MF-04 不在本次授权内。
  - **HW-3（MF-13，`core/norm_reduce.py` + `core/engine.py` 等，见 ADR-0014 §2）**: `NormReduceEngine` pipelining/multi-row/vectorized reduction 与 descriptor 内 DMA/compute overlap，降低 transformer Norm/Softmax 模拟周期；严格保持 0-ULP 与 causal `ROW_SOFTMAX` 语义。
  - 阶段顺序：在 Phase 7 软件稳定之后、Phase 8 最终验收之前插入 **Phase H1、Phase H2、Phase H3**；每相有 `Hn-DR` 设计评审/能力冻结（先于任何 RTL 编辑）、`IMP-RTL`/`IMP-COMP`/`IMP-RT`/`IMP-TEST` 分工、`V-STATIC-Hn`/`V-SIM-Hn`、独立可回滚提交、单样本定向 `xsim` + 0-ULP + 当前能力启用正向/能力缺失或不匹配确定性拒绝负向回归（**〔E-09 clean-build〕不再要求 pre-refactor bitstream/package 互相兼容或旧编码 fallback**）；无板级测试直到 Phase 8 `V-HW-FINAL`（覆盖当前 ABI v3 执行语义 + H1-H3 生产路径）。当前代能力位/描述符位/编码由 `Hn-DR` 明确冻结、`spec/`+`tools/gen_contracts.py` 单一真源更新、H1-H3 可在 Hn-DR 修改/分配当前代 64B `HWTileDesc` 位/编码而不保留旧 reserved-bit 语义/旧 bitstream 行为（仍保持当前 HW ABI v3 单 in-order CommandRing/TileEngine/互斥 mux 语义，无多引擎/异步调度器/跨 descriptor 重叠）、禁止事项与风险缓解见 `doc/adr/0014-minimal-rtl-enabler-program.md` 与修订后的 ADR-0001。
- **〔执行澄清 E-09〕2026-12-16 用户 clean-build 裁定（取代一切旧 bitstream/旧 package/旧编码/旧路径兼容义务）**: 用户明确裁定：*"目前refactor，可以尽可能drop legacy support，新的bitstream也不用兼容老的。就当作是目前clean build开始。"* 该裁定适用于本计划所有阶段与相应 ADR/权威文档：
  - **当前树唯一基线**: compiler/runtime/kernel/adapters/firmware/bitstream 从当前树一起构建（clean build）；不承担任何 pre-refactor 软件、package ABI v4/v5、旧 bitstream、旧编码、旧 descriptor/CSR 行为、旧 URI 或 legacy 路径的 backward compatibility 义务；不保留兼容接受 fixture、旧 reader/fallback 或旧 bitstream 行为保持要求。
  - **旧版本/不支持特性确定性拒绝**: 旧 package ABI v4/v5 及未知/未来版本、未知/不支持 step/capability/geometry 组合在解析/校验边界确定性拒绝（按契约 `LITENPU_ERR_BAD_ABI`、`LITENPU_ERR_HW_CAPS_MISMATCH`、`LITENPU_ERR_UNSUPPORTED_OP`/`LITENPU_ERR_BAD_PLAN` 等），不得静默降级、回退旧编码或接受旧 fixture；保留 robustness 负向测试（clean reject），不保留兼容接受测试/fixture。
  - **当前 bitstream↔当前 package 配对**: `feature_mask`/`required_features`/`hw_geometry` 仅保证**当前 clean-build bitstream 与当前 package**的配对与当前构建的特性选择/契约门控，不是旧版本兼容机制；任一不匹配确定性拒绝（`LITENPU_ERR_HW_CAPS_MISMATCH` 等）。能力位仍为当前构建特性选择/契约门控：feature 缺失时给出确定性 compile/load 诊断或显式 CPU fallback（**不得使用旧编码 fallback**）。
  - **删除门禁（A-07 不放松）**: 物理删除仍须替代路径/验证先 green；Phase 3B 可在 R1 + R2-SIM 与替代路径 green 前提下，尽可能激进地删除 legacy-only 代码、测试、fixture、兼容 shim、baseline 例外、helper/alias/firmware/harness 路径与过时兼容文档；v4/v5 接受路径移除 + v6-only compiler/loader 切换仍留在 Phase 4（E-02），Phase 4 移除接受路径/旧 reader/fallback 与接受 fixture，仅保留旧版本/未知版本/损坏输入 clean-reject 负向测试。`software/pcie_boot_rom/` 及所需 `software/include/litenpu_abi.h`/`litenpu_hal.h` 始终为 production 资产，不随 legacy 删除。
  - **H1-H3 修订**: Phase H1/H2/H3 不再要求旧 bitstream/旧 package 兼容、旧编码 fallback，或保留旧 RTL/descriptor 行为；H 相可在 `Hn-DR` 显式冻结的当前代 64B `HWTileDesc` 位/编码与 spec/generator 单一真源下修改/分配当前代位域（不保留旧 reserved-bit 语义/旧 bitstream 行为），仍保持当前 HW ABI v3 单 in-order CommandRing/TileEngine/互斥 mux 语义、禁止多引擎/异步调度器/跨 descriptor 重叠、真实 `HWTileDesc`/reloc/`BASE_REG`/`OP_SET_BASE`、0-ULP、单样本定向 `xsim`、有限 RTL 例外，且 Phase 8 前不做板级测试；每相以当前 feature 启用正向 + 能力缺失/bitstream-package 不匹配确定性拒绝负向测试取代 pre-refactor 兼容/能力缺失 fallback 回归。
  - **回滚语义**: 回滚 = revert 当前树对应提交并 clean rebuild（H 相回滚当前树 RTL/compiler/runtime 提交并重建）；不承诺旧 bitstream/旧 package 仍可运行；Phase 3B 回滚仍按 A-11 重跑 R1 + R2-SIM 验证恢复后的当前树路径，不作旧兼容承诺。

---

## 0. 〔增补 A-00〕2026-12-16B 评审增补

> 本节及全文所有以 **〔增补 A-xx〕** 开头的内容均为 2026-12-16B 架构评审新增。增补不改变 §1.1 已确认的架构主干（canonical tensor/layout 契约、不可变 `ExecutionPlan`、纯 layout primitives、单版本 package ABI、RTL 冻结），也不新增任何 RTL 工作项。

### 0.1 标记约定（A-00）

| 标记 | 含义 |
|---|---|
| `〔增补 A-xx〕` | 本次评审新增的段落 / 行 / 表格单元；`xx` 为「附录 A」中的增补 ID |
| `〔增补 A-xx 修订〕` | 本次评审对原有条款的修改（原条款原文保留可读，修改以插入形式标注） |
| `〔增补 A-xx 移交〕` | 本次评审把某出口条件 / 任务从原阶段移到另一阶段 |

- 〔增补 A-00〕**统一术语替换**：A-10 把 Phase 3 拆为 3A / 3B 后，全文既有正文中出现的"Phase 3 删除"/"Phase 3 迁移"/"Phase 3 硬删除"/"Phase 3 后"等表述，**一律理解为指 Phase 3B（删除面）**；涉及"契约冻结 / spec / skeleton / 测试 / lint"的表述指 Phase 3A。为避免大范围改写既有正文（违背"未标记正文保持原样"），此处做统一定义，不再逐句标注。

### 0.2 阻塞项 B1：权威文档在工作树中缺失（A-01）

> **状态更新（2026-12-16C，执行澄清 E-05）**: **已解除**——已逐项恢复已跟踪文档（未运行 `git checkout -- doc/` 覆盖更新后的执行计划），ADR `0005`–`0012` 已全部落盘到 `doc/adr/`，且已跟踪权威文档无 `D` 状态；Phase 2 出口文档门禁（第 3 步）继续保留。以下事实与处理动作保留为历史记录。

**事实**（2026-12-16B 在工作树逐项核对）：

- `doc/ARCHITECTURE.md`、`doc/COMPATIBILITY.md`、`doc/PRODUCTION_INVENTORY.md`、`doc/adr/0000-template.md` … `doc/adr/0004-backend-uri-policy.md` 在 `899b0ec` 中为**已跟踪**文件，但当时工作树状态为 `D`（deleted，未提交；历史快照，已由 E-05 解除）：`git status --short` 可见，`git diff --stat` 统计 `26 files changed, 297 insertions(+), 1562 deletions(-)`。
- `doc/adr/0005`–`0012`（§1.3 与 Phase 2 / Phase 3 反复引为权威的契约 ADR）**在磁盘上不存在**，`doc/adr/` 目录本身也不存在。
- 已落地代码/工具侧事实〔增补 A-02：本次抽查属实，登记为基线，无需改动〕：`driver/common/*.c` 合计 22705 行（`runner 5996` / `cpu_fallback 4493` / `session 3840` / `scheduler 2922` / `cmd_builder 2804` / `bo 1505` / `weight_pack 757` / `diag_core 388`）；`LITENPU_PKG_ABI_VERSION 5u` 且 `LITENPU_PKG_ABI_VERSION_MIN 4u`（v4 仍被接受，"目标 v6-only"的差距确认存在）；`tools/check_layers.py`、`tools/capture_baseline.py`、`tools/capture_structural_baseline.py`、`test/test_architecture_boundaries.py`、`test/test_perf_structures.py`、`test/test_phase1_guardrails.py`、`driver/sources.mk`、`compiler/{emulator,geometry,capabilities,diagnostics}.py`、`driver/include/internal/litenpu_{package,bo,profile,context}.h` 均存在；`software/src/`、`software/include/litenpu_runtime.h`、`software/include/litenpu_scheduler.h` 仍存在（Phase 3B 待删项）。

**结论**: Phase 2 / Phase 3 的门禁当前**没有可引用的规范文本**，`V-STATIC-P2` / `V-STATIC-P3A` 的"ADR 覆盖 §1.3 全部契约项"无法判定为 PASS。

**B1 处理动作**（必须早于 Phase 2 验收，且早于任何 Phase 3B 提交）：

1. `git checkout -- doc/` 恢复 `ARCHITECTURE.md` / `COMPATIBILITY.md` / `PRODUCTION_INVENTORY.md` / `doc/adr/0000`–`0004`；或确认是有意迁移并提交到新路径。二者取一，**不得留 `D` 状态**。
2. 把 ADR `0005`–`0012` 真正落盘到 `doc/adr/`（本文档已把它们的内容写成条款，但文件不存在）；或把依赖它们的条款降级为"待写 ADR"。二者取一，**不得以本文档条款代替 ADR 文件**。
3. Phase 2 出口条件增加机器可判定检查：`doc/adr/0005-*.md` … `0012-*.md` 全部存在，且 `git status --porcelain doc/` 对已跟踪文档为空。

### 0.3 增补总览

| ID | 位置 | 增补内容（一句话） |
|---|---|---|
| A-00 | §0 / 全文 | 标记约定与增补索引 |
| A-01 | §0.2、Phase 2 出口 | 阻塞项 B1：权威文档缺失，Phase 2/3 门禁无规范可引 |
| A-02 | §0.2 | 已落地代码/工具侧事实登记（LOC、`LITENPU_PKG_ABI_VERSION 5u`/`MIN 4u`、已存在的工具与内部头） |
| A-03 | §1.3.7 | capability/geometry 单一真源的"或"定案为「spec 生成」 |
| A-04 | §1.3.13 | legacy 硬删除加入 R1/R2 前置门禁与回滚例外 |
| A-05 | §2.9 | 独立 oracle 冻结（numpy emulator + 冻结 golden 语料，不得并入共享实现） |
| A-06 | §2.10 | plan / descriptor 资源预算门禁 |
| A-07 | §2.11 | 破坏性删除门禁（替代实现必须先跑通） |
| A-08 | §2.12 | 性能/结构项必须有数值目标，空目标 = 门禁未定义 |
| A-09 | Phase 2 出口 | partitioner 一致性判定移交 Phase 6 出口 |
| A-10 | Phase 3 | Phase 3 拆分为 3A（加法）/ 3B（删除），附 R1 最小垂直切片 |
| A-11 | 新 Phase 3B、Phase 5 | 硬删除阶段、R1/R2 门禁、回滚语义修正 |
| A-12 | Phase 4 目标 | v6 发射与 oracle 独立性并行；跨阶段合并顺序 |
| A-13 | §5.7 | 性能/资源目标与度量矩阵（含"执行前必须填定"规则） |
| A-14 | §5.8 | 增补验证命令（R1 / R2 / oracle / plan 预算） |
| A-15 | §5.6 | 验收报告字段增补 |
| A-16 | §0.4 | 文档拆分与任务表加 `task_id`/`status` 的建议（本次不执行） |
| A-17 | §1.3.14、Phase 3A/4/5、§5.7–5.8 | 重定位契约：address-free descriptor 模板 + `lp_reloc_t`，emitter 归 compiler，runtime 只 patch |
| A-18 | §1.3.8、Phase 3A/4/5、§5.8 | package 基数定案：v6 恰含 1 个 `ExecutionPlan`，`LITENPU_ERR_PLAN_COUNT`，shape bucket 走未来 `PLAN_DIRECTORY` |
| A-19 | §1.3.3、Phase 2/5/6、§5.8 | 并发句柄语义：`slot` 公开为 `litenpu_context_t`（execution context），并冻结 context 间/内并发规则与线程安全矩阵 |
| A-20 | §1.3.12、§2.13–14、Phase 3A/5、§5.7–5.8 | step 并发表达：`engine_id` + 静态 `waits_on[]` 部分序，让 DMA/计算/规约可重叠；禁止动态调度 |
| A-21 | §1.3.8/12/14、Phase 3A/4、§5.7 | plan 定为 **tile 级**产物（runtime 不推导 geometry）+ package header 增 **HW 几何指纹**绑定校验 |
| A-22 | §1.3.4/8/12、§2.13、Phase 4、§5.8 | 三个零成本契约：`source_op_index`/name 定位、`lp_step_kind_t` 闭合 + 覆盖率矩阵、model load 设备内存准入 |
| A-23 | §1.3.12、§2.15、Phase 3A/4、§5.8 | **修正 A-20**：重叠许可改由 `access[]` 区间冲突（RAW/WAR/WAW）推导，validator 复核冲突闭包；`engine_id` 仅表示资源互斥 |
| A-24 | §1.3.12、§2.15、Phase 3A/5、§5.7–5.8 | tile 循环流水表示 `tile_loop{tile_count, pipe_depth, stages[lag]}`：compiler 声明、runtime 机械执行，不展开进 `steps[]` |
| A-25 | §0.5 | **§1.3 冻结声明**：此后契约只经 ADR 修订；本文件不再追加契约条文 |

### 0.4 文档治理建议（A-16，本次不执行）

- 现文档同一段叠了三层 `superseded`（例：§1.1 第 7 条、§1.3 的 legacy 条款、Phase 1 "结构实现结果"与 Phase 1 出口条件），新维护者无法判定哪句是**现行要求**，门禁也无法机器化。
- 建议拆三份：`doc/ARCHITECTURE.md`（只写**现状**规范）、`doc/adr/`（**决策日志**，历史留在各自 ADR 内）、本文件（只写**未完成阶段**任务与可判定出口条件）。已完成 Phase 0/1/2 压缩为"事实 + 指纹（commit hash / 测试名）"，不再在计划正文里继续修订。
- 阶段任务表建议为每行增加 `task_id` 与 `status`（`DONE` / `TODO` / `BLOCKED`）字段，`ORCH` 可据此做门禁 diff，避免"已完成"与"待做"混排。
- 以上为本轮评审建议，**未修改本文件既有正文结构**；如需执行另开 PR。

### 0.5 §1.3 冻结声明（A-25）

- 自 A-23 / A-24 落盘起，**§1.3 的 14 条契约视为冻结的 v6 契约基线**，本文件不再直接改写契约条文。
- 后续任何语义变更只能通过 `doc/adr/` 的正式修订（新增 ADR 或 supersede），并在 §1.3 对应条目上追加 `〔ADR-xxxx 修订〕` 指针；执行计划只记录"阶段任务与出口条件"，不承载契约定义。
- 允许的例外：笔误与纯措辞澄清（不改变语义）可直接改，但必须在「附录 A」登记一条记录。
- 目的：终止"计划文档自我审查 → 追加增补 → 再自审"的循环，把变更成本从"改计划正文"转移到"写 ADR + 记录理由与替代方案"。当前文档已有 25 条增补、775+ 行，继续追加的边际收益已低于维护成本（详见 §0.4）。
- 与 §0.2 阻塞项 B1 的关系：**B1 必须先解决**（ADR `0005`–`0012` 落盘），否则冻结的契约没有权威载体，"冻结"只是一句话。

---

## 1. 参考计划核验结论

### 1.1 架构适配性判断

参考计划的总体架构**适合作为 LiteNPU 的目标 NPU 软件栈主干**，以下决策保留：

1. 分层边界：`adapter/app -> public API (litenpu.h) -> runtime core -> backend/bus/kernel/bare-metal -> RTL`；compiler/packer 作为独立构建期工具链。
2. 编译期与运行期分离：compiler 通过 `layout_normalize` pass 与 plan builder 冻结模型语义、canonical tensor/layout 契约、不可变 `ExecutionPlan`（显式 `tensors[]`/有序 `steps[]`/layout transforms/memory-arena-BO-lifetime plan/diagnostics）、layout/padding/weight/arena plan 与结构化 diagnostics；runtime 只校验并执行冻结 plan，不重新推导 geometry/layout/stride/tail/padding/quant（ADR-0011）。
3. 唯一稳定 public C API：adapter runtime 只依赖 `litenpu.h`；内部头不对外安装。
4. 统一 backend ops 与显式状态所有权：`device/model/session/runner/slot` 上下文、baked/stream descriptor 分离、per-slot 状态〔增补 A-19：`slot` 对外定名 `litenpu_context_t`，见 §1.3 第 3 条〕；`litenpu_backend_ops_t` 仅为版本化平台传输边界（open/caps/alloc/sync/submit/wait/irq/close 等），不承载 model/op/layout 语义（Phase 2 契约修订）。
5. 单一规则来源：ABI/package/capability/geometry/HWFeature/UAPI 契约由 spec 或跨语言 contract tests 保证一致；layout/stride/tail/padding/quant 规则集中于 canonical tensor/layout 契约与纯 layout primitives 模块，不使用动态 hook/callback 分发（ADR-0011）。
6. 旧栈硬清理与构建裁剪：Phase 1 的历史隔离已由 **Phase 3 硬切换**取代：Phase 3B 直接删除旧 LXSL scheduler/固件/helper、`software/src`、旧 runtime/scheduler 头、旧别名与 legacy harness paths（不保留过渡/兼容 shim、无 `--legacy-lxsl`；〔E-09 clean-build〕并入 legacy-only 测试/fixture/兼容 shim/baseline 例外/过时兼容文档，以 A-07 替代路径 green 为前提）；旧 package v4/v5 接受路径移除与 v6-only parser/emitter 切换在 Phase 4 随完整 v6 compiler+loader 落地（E-02），旧版本/未知版本确定性拒绝（`LITENPU_ERR_BAD_ABI`），无旧 reader/fallback/接受 fixture；保留 production `software/pcie_boot_rom` 及其所需的 `software/include/litenpu_abi.h`/`litenpu_hal.h`（ADR-0012）。clean-build 下无任何旧 bitstream/package 兼容义务；目标仍为最终 Phase 8 前仅接受 v6-only package。
7. 代码不改动 TileEngine/CommandRing/CSR RTL；只通过现有 descriptor/CSR 契约工作。
8. **〔增补 A-17/A-18/A-19/A-20/A-21/A-23/A-24〕补充的"主流栈对齐"决策**: (a) 产物与地址解耦——compiler 发射 address-free `HWTileDesc` 模板 + `lp_reloc_t`，runtime 只做地址 patch（对齐 TensorRT relocation list / IREE buffer binding）；(b) 静态单 plan 产物——v6 package 恰含 1 个 `ExecutionPlan`，shape/batch 变化换 package（对齐 Vitis AI xmodel / Vela command stream）；(c) 并发单元公开为 execution context——`litenpu_context_t`，context 间并发安全、context 内 in-order（对齐 `IExecutionContext` / `InferRequest`，不引入显式 stream）；(d) **设备侧重叠可表达**——`lp_step_t` 带 `engine_id` + 静态 `waits_on[]` 部分序（对齐 IREE command buffer barrier / XLA async thunk）；(e) **plan 为 tile 级产物**——tile 划分在 compiler 冻结，package header 携带 HW 几何指纹与 bitstream 绑定校验；(f) **重叠的安全性可验证**——依赖由 arena 区间冲突（RAW/WAR/WAW）推导、validator 独立复核闭包（A-23）；**tile 流水由 compiler 声明** `tile_loop{pipe_depth, stages[lag]}`、runtime 机械执行（A-24）。以上七条分别在 §1.3 第 3 / 8 / 12 / 14 条冻结。

### 1.2 对参考计划的事实性纠偏与增补

以下条目来自只读审计，必须写入各阶段任务与验收标准：

1. **工作树与 MF 状态**
   - Phase 0 基线整理后：`build.sh`、`opencode1.json`、`test/profiling/reports/` 已按忽略规则处理；`test/onnx_models/manifest.json` 作为受跟踪的基线元数据在 Phase 0 提交中纳入（不再作为未跟踪生成物）；MF-03 草稿测试已移至 `build/refactor/drafts/test_v4_mf03_const_materialization.py` 移出 canonical discover。
   - MF-01 的 `desc_buf`/`stream_desc_buf` 分离已在 `bab8e47` 实现；`test/test_v4_mf01_runner_baking.py` 已跟踪；Phase 0 重点是独立验证与补边界覆盖。
   - MF-02 输入 prepack 已在 package ABI v5 中实现；`test/test_v4_mf02_input_prepack.py` 已跟踪。
   - MF-03 尚未实现：当前 package ABI 为 v5（历史当前树基线；目标为单版本 v6-only，v4/v5 不再接受）；未跟踪的 `test/test_v4_mf03_const_materialization.py`（1055 行）引用 9 个尚不存在的 ABI v6 符号，当前 import 即失败，并且会破坏 `unittest discover`。Phase 0 必须先隔离/移出该文件；Phase 3A 冻结 v6 schema/validator + ExecutionPlan/layout 契约与 v4/v5 clean-reject 负向测试（不保留 v4/v5 接受 fixture），Phase 4 按正式 ADR 实现完整 v6-only compiler+loader、移除 v4/v5 接受路径并重写/跟踪实现测试（E-02/E-04）。
   - kernel 不编译 `litenpu_runner.c`/`litenpu_session.c`；kernel 只共享 `litenpu_bo.c`、`litenpu_scheduler.c`，其用户 descriptor 校验位于 `driver/kernel/core/npu_graph.c` 的独立 UAPI 路径。

2. **单体文件规模确实需要拆分**
   - `driver/common/`：`litenpu_runner.c` 5996 行、`litenpu_cpu_fallback.c` 4493 行、`litenpu_session.c` 3842 行、`litenpu_scheduler.c` 2922 行、`litenpu_cmd_builder.c` 2804 行、`litenpu_bo.c` 1499 行、`litenpu_weight_pack.c` 757 行、`litenpu_diag_core.c` 388 行，总约 23k 行。
   - `compiler/lowering.py` + `lowering_passes.py` 约 4k 行；`compiler/onnx_frontend/context.py` 约 2.1k 行。

3. **公开 API / 打包 / 头文件边界**
   - `driver/include/litenpu.h` 已基本为高层 API，但包含 `litenpu_linux_init()` 等平台入口以及 `_reserved_hooks/_reserved_pools` 字段；Phase 2 应移出/隔离平台入口并明确版本策略。
   - `driver/include/internal/` 缺少计划中的独立 `litenpu_package.h`、`litenpu_bo.h`、`litenpu_profile.h`；package ABI 结构与 helpers 目前在 `litenpu_hw_regs.h`，BO/device API 在 `litenpu_driver.h`。
   - `setup.py` 硬编码 packages/package_data，基线时仍包含 `litenpu.compiler.onnx_frontend`、`litenpu.test.baremetal_lxsl`、`driver/common/*.c`、`backends/*.c` 等；**Phase 1 已移除 `litenpu.test.baremetal_lxsl` 包及固件 package_data，并在 `litenpu.driver` package_data 中补齐 `sources.mk`**（由 `test/test_phase1_guardrails.py` 护栏测试校验）。`litenpu.deploy` 曾安装 `legacy_lxsl.py` helper Python 文件但 `firmware/legacy_lxsl/firmware/` 固件源未打包；**该历史隔离状态已被 Phase 3 硬切换取代**：`deploy/legacy_lxsl.py`、`firmware/legacy_lxsl/` 与全部 legacy 路径直接删除，不再打包/过渡；Phase 3 同步更新打包并增加离线安装/导入检查。

4. **“纯 freestanding driver/common”存在实际边界泄漏**
   - `litenpu_session.c` 有 `#if defined(__linux__)` 下的 `getenv()`（读取 `LITENPU_DEVICE_URI`、`LITENPU_ALLOW_MOCK_FALLBACK`）。
   - `litenpu_bo.c` 有 `#if defined(LITENPU_LINK_LINUX_BACKENDS)` 弱符号 backend 注册钩子。
   - `tools/check_layers.py` 已实现 `driver/common` 弱符号/平台宏/`__linux__` 守卫检查并对现有泄漏记录窄基线例外，禁止新增；Phase 2/5 必须将其移入 backend/平台层或配置路径并删除对应基线例外。Phase 3 另加 layout/stride/tail 边界与禁止动态 hook、禁止 legacy 引用规则。

5. **运行时 profile 需明确，不可强制全场景无 malloc/无锁**
   - `driver/common` 目前无 POSIX 头/无 malloc，但 Linux 端需要真实锁、分配器和阻塞等待 hooks。
   - 定义两个 profile：**bare-metal/static/no-malloc/single-thread** 与 **hosted/Linux（可注入 allocator/mutex/clock/wait hooks）**；静态池容量改为显式 allocator/pool 容量。

6. **Source list 重复位置修正**
   - `demo/pcie_linux/Makefile` 与 `demo/riscv_linux/Makefile` 不直接编译 common sources，它们委派 `driver/Makefile`。
   - 基线实际重复/硬编码列表：`driver/Makefile` 的 backend 列表、`demo/baremetal/Makefile`、`driver/kernel/Makefile`、`test/test_v4_*.py` 与 `test/profiling/*.py` 的 C 构建列表、`software/__init__.py` 源码列表、`test/baremetal_lxsl/firmware/Makefile`、`software/pcie_boot_rom/Makefile`、`setup.py`。**Phase 1 更新**：已新增 `driver/sources.mk` 并接入 `driver/Makefile`/`demo/baremetal/Makefile`/`driver/kernel/Makefile`，并加入 `setup.py` `litenpu.driver` package_data；legacy firmware Makefile 移至 `firmware/legacy_lxsl/firmware/Makefile`；helper 移至 `deploy/legacy_lxsl.py`；test/profiling 显式 test-only 列表仍保留待后续阶段迁移。

7. **Legacy LXSL 依赖比参考计划描述更深（Phase 1 隔离历史已被 Phase 3 硬删除取代）**
   - 基线时 `software/__init__.py` 在生产包内硬编码 `test/baremetal_lxsl/firmware` 并导出旧源码列表，`setup.py` 将 `litenpu.test.baremetal_lxsl` 打包；**Phase 1 历史结果**：解除该生产包依赖，固件迁至 `firmware/legacy_lxsl/firmware/`、helper 移至 `deploy/legacy_lxsl.py`，`software/src` 标记 deprecated。**Phase 3 硬切换修订**：上述 `firmware/legacy_lxsl/`、`deploy/legacy_lxsl.py`、`software/src`、`software/__init__.py` deprecated helpers 与 legacy headers（`software/include/litenpu_runtime.h`、`litenpu_scheduler.h`）全部直接删除，不保留过渡/兼容 shim（ADR-0012）；旧 job scheduler ABI v2 同步移除。
   - `deploy/build_hw.py` 无条件 import/构建 scheduler firmware；`deploy/bundle.py` 自动构建或要求固件；`deploy/transport.py`、`bench/run_hw_test.py`、`bench/analyze_bottlenecks.py`、`bench/runners/runner.py`、`test/harness/backends.py`、`test/harness/cli.py` 均依赖 LXSL client/firmware。**Phase 3 修订**：这些 LXSL 固件/client/framed serial scheduler parser/transport 路径全部移除；deploy/bench/harness 迁移到生产 `npu://`/`baremetal://` 或新 plan/runtime/mock/emulator，或删除相应 tier。
   - `c_sw` 不仅依赖 `software/src` 的 `runtime.c`/`ops_cpu.c`/`loader.c`/`scheduler.c`/`hw_dispatch.c`/`litenpu_hal_sw.c`，`migen_sim`/`xsim` harness 与 `bench/runners/runner.py` 也编译 `software/src`（含 `litenpu_hal_litex.c`）。**Phase 3 修订**：依赖旧 runtime/LXSL 的 `c_sw`/`migen_sim`/`xsim`/`fpga` LXSL 路径必须迁移到新 plan/runtime/mock/emulator 或移除，不保留旧 runtime/reference shim。
   - `software/pcie_boot_rom` 依赖 `software/include/litenpu_abi.h` 与 `litenpu_hal.h`；这些头又重复 package ABI v5/旧协议/`litenpu_hw_tile_desc_t`；`litenpu_hal_litex.c` 与 `pcie_boot_rom/main.c` 重复 CSR offsets。**Phase 3 修订**：仅删除 legacy 头 `software/include/litenpu_runtime.h` 与 `litenpu_scheduler.h`；保留 `software/pcie_boot_rom/` 与所需 `litenpu_abi.h`/`litenpu_hal.h`（非 legacy），ABI/CSR 去重与 v6 对齐在 Phase 4/7 处理。
   - Phase 1 的历史“先解除生产包依赖、不能直接删除”约束已被 Phase 3 硬切换取代：Phase 3 直接删除全部 legacy（保留 `software/pcie_boot_rom/` 与前述两个必需头），不再等待后续阶段迁移；最终目录（`firmware/pcie_boot_rom` vs 保留 `software/pcie_boot_rom`）仍需 ADR 决策（Phase 8 前）。

8. **Harness tier 与慢速仿真**
   - `test/harness/pipeline.py` 的 `ALL_TIERS = ir, emulator, c_sw, migen_sim, xsim, fpga`；**没有 `mock` tier**；mock 仅是 C backend（`backend_mock.c` + `mock_tile_exec.c`）与 host C 测试。**Phase 3 硬切换修订**：依赖 `software/src` 的 `c_sw`/`migen_sim`/`xsim` 与依赖 LXSL firmware 的 `fpga` tier 必须迁移到新 plan/runtime/mock/emulator（例如 host/mock runtime tier）或移除，不保留 legacy 过渡路径；最终 `fpga` tier 只走生产 `npu://`/`baremetal://` 路径。
   - `--tiers all` 会展开包含 `migen_sim`，必须禁止用于大图/多样本；使用显式 tier 列表。
   - xsim 在 Vivado 工具缺失时静默 skip；`test_p1_2_pipeline` 无 xsim 时会回退 `migen_sim`；RISC-V GCC、ORT 库、平台模块缺失也会 skip。验收必须审查 skip 报告。
   - `test/model_matrix/run_matrix.py` 已排除 `migen_sim` 并限制 xsim 每行 1 样本，可作为 family smoke 标准入口。

9. **缺失的 helper/test 需新建**
   - Phase 0 已交付：`tools/check_layers.py`、`test/test_architecture_boundaries.py`、`test/test_perf_structures.py`、`tools/capture_baseline.py`、`tools/capture_structural_baseline.py`；Phase 2 已交付并全绿：`test/test_abi_compat.py`（10/10）与 `test/test_capability_matrix.py`（10/10）；仍在后续阶段规划中：`tools/validate_package.py`、`tools/check_abi.py`、`test/profiling/compare_profile.py`（Phase 2/8）；Phase 3 新增 layout algebra Python/C/emulator parity property tests、plan schema/validation 与 v4/v5 clean-rejection 测试、layout/legacy boundary lint 规则。〔增补 A-14〕其他交付物：`spec/capability_geometry.json`（capability/geometry 机器可读真源）、`tools/gen_contracts.py`（含 `--check` + tamper 反向测试）已按 E-03 在 Phase 2 交付并全绿（`test_abi_compat.py` 10/10、`test_capability_matrix.py` 10/10）；`tools/plan_budget.py`、`test/test_oracle_independence.py`、`test/test_golden_corpus.py` 归 Phase 3A 后续交付，见 §5.8。〔增补 A-20/A-21/A-22〕再新增后续阶段交付物：`test/test_plan_schedule.py`、`test/test_hw_geometry_fingerprint.py`、`test/test_step_kind_coverage.py`、package header 的 `hw_geometry` 指纹字段与 `NAMES` section schema（Phase 3A）。〔增补 A-23/A-24〕再新增：`lp_step_t.access[]` 区间语义与冲突闭包校验器、`tile_loop`/`pipe_depth`/`stages[].lag` schema、`test/test_tile_pipeline.py`（Phase 3A 冻结 + Phase 5 落地）。
   - 旧 `test/profiling/families/*.py` 与 `test/profiling/reports/` 仍引用 MF-01 之前的旧行号/旧 `desc_buf` hybrid 结论，不作为已验证基线；Phase 0 基线由 `python3 tools/capture_baseline.py` 生成到 `build/refactor/baseline/baseline.json` 与 `build/refactor/baseline/structural_baseline.json`（compile-only 结构/家族指标，无 `migen.sim`）。

10. **硬件验证与路径卫生**
    - 基线时硬件验证 `deploy/build_hw.py`/`bundle.py`/`bench/run_hw_test.py`/`verify_harness.py --tiers ...,fpga` 强依赖 LXSL scheduler firmware 与 SFL 流程。**Phase 1 历史隔离结果**：legacy firmware 移至 `firmware/legacy_lxsl/firmware/`，helper 移至 `deploy/legacy_lxsl.py`，deploy/bench/harness 引用已显式标注 LEGACY/DEPRECATED 并保持过渡链路可用（见 `doc/COMPATIBILITY.md` 第 4 节）。**Phase 3 硬切换修订（取代过渡链路）**：删除 `firmware/legacy_lxsl/`、`deploy/legacy_lxsl.py`、LXSLClient/串口 scheduler parser/transport 与旧 job scheduler ABI v2；无 `--legacy-lxsl`、无过渡 LXSL 硬件路径；deploy/bench/harness 的 FPGA/验证路径迁移到生产 `npu://`/`baremetal://` 或新 plan/runtime/mock/emulator；最终 `V-HW-FINAL` 仅验证生产路径。
    - 未发现工作区绝对路径，但存在固定默认设备/系统路径（串口默认设备、sysfs PCI 根、工具库目录）；新代码/脚本/测试/文档禁止引入绝对路径。**Phase 1 已清理文档/帮助/注释与测试中的设备节点路径字面量并裁剪对应基线例外**；剩余固定运行时默认值在 Phase 7/8 改为环境变量或显式参数。`.env.local` 属本地忽略文件，不进入版本控制，也不作为脚本/文档依赖。
    - 所有构建/仿真产物写入相对 `build/`（建议 `build/refactor/...`）；禁止提交生成文件。

### 1.3 必须在 Phase 2 冻结、作为拆文件前置的契约（含 Phase 3 硬切换/无兼容修订）

1. Public API 表面与版本策略（包含 async/batch/BO/raw quantized view/BO import/export）；`litenpu_linux_init()` 等平台入口移出公开头。
2. `litenpu_backend_ops_t` 完整语义：init/open/close、capability、alloc/free/import/export/map/unmap、range sync、submit/wait/fence/poll、cancel/reset、stats/error translation；显式 link-time registry；版本化 vtable/编译期契约。**Phase 3 契约边界**：该 vtable 仅为平台传输边界（open/caps/alloc/sync/submit/wait/irq/close 等），不承载 model/op/layout 语义；禁止用动态 hook/callback 扩展 layout/stride/tail/quant/operator 分发（ADR-0011）。
3. device/model/session/runner/slot 的 owner、lifetime、线程安全矩阵、并发语义；batch/multi-step/async/slot/fence 的定义、顺序、超时、取消、错误传播、销毁时在途任务处理；model 拥有不可变 package/plan/tensor descriptors，runner 为 plan executor，slot 拥有 workspace；layout/primitives 模块归属 `IMP-RT`/`IMP-COMP` 契约。
   - **〔增补 A-19〕并发句柄语义对齐主流 `execution context`（Phase 2 冻结，ADR-0007 修订）**:
     - **命名与层级定案**: `model` = 不可变 executable（含 v6 plan + 常量/权重，load 后只读可共享）；`runner` = **内部** plan executor（无用户可见状态，不对外）；`slot` **改名并公开**为 execution context（`litenpu_context_t`，语义等同 `IExecutionContext` / OpenVINO `InferRequest` / VART `Runner` 实例），持有 workspace、BO 引用、在途状态与错误状态。public API 中禁止出现 "slot" 字样（内部头可保留）。
     - **公开 API 形状（第一参数一律为 context）**: `litenpu_context_cfg_init_default()`、`litenpu_model_create_context(model, cfg, &ctx)`、`litenpu_context_destroy()`、`litenpu_context_bind_io()`（命名 binding + 静态 shape 校验）、`litenpu_context_run[_async]()`、`litenpu_context_poll`/`wait`/`cancel`、`litenpu_context_run_batch()`、`litenpu_context_last_error()`。`device`/`model` 不再出现在执行入口。
     - **并发规则（可判定）**: 同一 `model` 可创建 N ≥ 1 个 context，**context 之间并发安全**；**同一 context 内 in-order 串行**，并发提交第二个任务返回 `LITENPU_ERR_BUSY`（禁止静默排队、禁止隐式串行锁）。**不引入显式 `stream` 对象**（与 OpenVINO / TFLite 一致：并发单元即 context）；若未来需要 stream，通过 `litenpu_context_cfg_t` 保留字段增量扩展，不改 ABI。
     - **线程安全矩阵（ADR-0007 必须逐项列出并对应测试名）**: `device` 并发安全（锁在 backend 层）；`model` 并发只读安全；`context` **非**线程安全（每线程各持一个）；`bo` 的 sync 并发安全、内容访问不保证。
     - **`session` 的归宿**: 现有 `litenpu_session_*` 保留为**公开 API 稳定糖**（内部 = 1 model + 1 隐式 context），**不视为 legacy**，`run_async`/`poll`/`wait` 映射到该隐式 context；adapter/demo 新代码一律用 context。
     - **验收**: `test_context_concurrency.py`（N context 并发 0-ULP、同 context 并发返回 `BUSY`、销毁时在途任务语义、workspace 隔离）+ public header 自包含编译测试覆盖新句柄。Phase 2 冻结语义、Phase 5 落地实现、Phase 6 adapter 切换。
4. 三类分配器：runtime metadata pool、device/BO memory（对齐/DMA/cache/大小上限/OOM）、slot workspace suballocator；range sync/coherency 属于 backend 契约。
   - **〔增补 A-22〕model load 的设备内存准入（多模型驻留）**: 三类分配器之上需要一层**准入检查**——`litenpu_model_load_*` 完成 plan/常量解析后，用 plan 的 memory plan 算出该 model 的常驻需求（权重/常量/元数据，不含 context workspace），与 `litenpu_get_device_info` 报的可用容量比对；不足时**在 load 阶段**返回确定错误（`LITENPU_ERR_OOM` 子类，带需求/可用数值），**不得**推迟到首次 run 才失败。ADR-0008 增"多 model 驻留预算 + 回收/mmap 复用"一节。overlay 架构"换 `pkg.bin` 不换 bitstream"的日常可用性依赖这一层（256 MiB DDR2 上同时驻留两个模型是现实场景）。
5. Descriptor/BO 生命周期：baked vs stream 分离、in-flight 引用计数/pin、destroy/timeout/cancel/reset 时的 orphan 处理；kernel 对用户 descriptor/BO 句柄/地址范围的校验与信任边界。
6. Kernel UAPI：版本/查询机制、结构 version/size、固定宽度、保留字段、32/64 位布局断言、用户/内核头一致快照；bus ops 仅 probe/map/irq/dma/transfer/reset/cache/MSI。
7. Compiler plan/IR/diagnostics schema 与 capability/geometry 单一规则表（机器可读 spec 生成或 regeneration-diff tests），覆盖 `common.py`/C headers/UAPI/packer 与 RTL 常量（RTL 只读对照）。
   - **〔增补 A-03〕定案（取代上面的"或"）**: 冻结条款里出现二选一等于未冻结。定为——**机器可读 spec 是唯一真源**（`spec/capability_geometry.yaml` 或等价的 `compiler/spec/` 数据文件），由 `tools/gen_contracts.py` 生成 `driver/include/internal/litenpu_capability_gen.h`、`common.py` 的真源常量与 UAPI 常量头；生成物带 `DO NOT EDIT` 头 + CI `regenerate-diff`（生成结果与提交内容不一致即失败）；RTL 侧只做**只读断言**（测试期比对 `core/` 常量与生成值，不改 RTL）；`compiler/geometry.py` / `compiler/capabilities.py` 只做查询与校验，**不得再持有第二份字面量真源**。
   - 〔增补 A-03〕验收: `python3 tools/gen_contracts.py --check` 退出码 0；故意篡改任一生成物后该检查必须失败（反向测试，防止空壳）。
8. Package ABI **单版本 v6-only** 设计 ADR（ADR-0010 经 ADR-0012 修订）：带版本号 section 目录/TLV（offset/size/alignment/flags/hash），承载 ExecutionPlan/tensor layout/quant section 与常量 section；明确 CRC/越界/重叠/对齐/哈希校验；编译/运行/emulator 仅接受 v6，**v4/v5 旧包在解析前干净拒绝**（`LITENPU_ERR_BAD_ABI` 等确定错误），不保留旧 reader/旧包 fallback 与 v4/v5 兼容矩阵；区分编译器常量折叠/零权重 GEMM 拒绝与用户合法全零权重（ADR-0010/0011/0012）。
   - **〔增补 A-18〕package ↔ plan 基数定案（"恰含 1 个 ExecutionPlan"）**:
     - **定案**: v6 package **恰好包含 1 个 `ExecutionPlan`**；模型 shape/batch 在编译期完全静态；shape/batch 变化 = 重新编译并更换 package（与 Vitis AI xmodel、Vela command stream 的静态产物模型一致，也与 §2 约束 8 的 v6-only 一致）。
     - **校验与错误**: loader 解析 section directory 后**先校验 plan 基数**；`0` 个或 `>1` 个 plan section 一律在解析前干净拒绝，新增确定错误 `LITENPU_ERR_PLAN_COUNT`；plan 内 `tensors[].dims` 必须与 package 内 tensor descriptor 一致（防篡改），不一致返回 `LITENPU_ERR_BAD_PACKAGE`。
     - **未来扩展的非破坏路径**: 若将来需要 shape bucket，**不是**在现有 section 里塞多个 plan，而是新增 section id `PLAN_DIRECTORY`（`shape_signature → plan_section_offset`）并给 `litenpu_model_create_context` 增加 shape 选择参数；v6 **预留 section id 号段但不实现**，禁止出现未声明的 plan section。
     - **验收**: `test_plan_cardinality.py`（0 个 / 2 个 / 损坏 directory → 干净拒绝且错误码确定）+ `litenpu_model_num_inputs`/`num_outputs` 从 plan 读取的回归 + `--strict-hw` 下不支持的 shape/batch 组合给出明确诊断（不得静默降级 CPU）。
   - **〔增补 A-21〕HW 几何指纹（package ↔ bitstream 绑定校验）**: tile 级 plan 依赖 bitstream 的 `TILE_M/N/K`、`SIMD_K`、`LANES_N`、`DMA_BUS_WIDTH`、`ONCHIP_ARENA_BYTES`。定案：v6 package header 增加 `hw_geometry` 指纹子结构（上述字段显式记录 + 一个覆盖 hash），load 时与 CSR 实测值**逐字段比对**，任一不符返回 `LITENPU_ERR_HW_CAPS_MISMATCH`（复用现有错误语义，不新增码）；`required_features` 校验保持不变并与之**并列**（两者都过才放行）。
     - 理由：**本条修订前** `grep TILE_M` 在本文档为 0（即契约只校验 `feature_mask`）；用不同 `TILE_M` 重综合的 bitstream 拿旧包会**静默算错**，而不是报错。
     - 验收：合成"同 `feature_mask`、不同 `TILE_M`/`SIMD_K`"的负向 fixture，必须逐字段拒绝并输出"期望 vs 实测"诊断行；`--strict-hw` 下该诊断不得降级为 warning。
9. 两个构建 profile（bare-metal static/no-malloc/single-thread；hosted/Linux 可注入 hooks）与头文件依赖规则。
10. 文档跟踪策略与 `firmware/` vs `software/pcie_boot_rom` 目录决策 ADR；Phase 3 删除 legacy（保留 `software/pcie_boot_rom` 与 `software/include/litenpu_abi.h`/`litenpu_hal.h`）。
11. **Canonical tensor/layout 契约（ADR-0011）**：`lp_tensor_desc_t`（addr、dims、byte/element strides、row_stride_bytes、offset、valid_m/n/k tails、dtype、layout_kind、quant_desc、flags）、有限 `lp_layout_kind_t`（RAW/PADDED_ROW/TILED_BLOCKED/ONCHIP）、`lp_quant_desc_t`、显式 memory spans；禁止 runtime 分散组合解释 `STRIDED_*`/`PAD64_*`/`TILE_BLOCKED_*`/IO layout/prepack flags。
12. **不可变 `ExecutionPlan` 与纯 layout primitives（ADR-0011）**：`tensors[]`、有序 `steps[]`、显式 layout transforms、memory/arena/BO/lifetime plan、diagnostics；闭合 `lp_step_kind_t`（COMPUTE_HW、COMPUTE_CPU、COPY_STRIDED、PAD_TAIL、TRANSPOSE、COMPACT_ROWS、QUANTIZE/DEQUANTIZE、SYNC_RANGE 等）；compiler `layout_normalize` pass + plan builder 冻结全部 layout/stride/tail/padding/prepack/quant 决策，runtime 只加载/校验/执行不推导；纯 layout primitives 模块（`driver/common/layout/` 或等价内部模块）的 typed/deterministic/side-effect-free API（copy_strided、pad_tail、transpose、compact_rows、quantize/dequantize、im2col/pad），由 CPU fallback、host/mock runtime、compiler/emulator parity tests 共享；operator math 与 layout handling 分离；cmd/descriptor emitter 将 plan lower 到 `HWTileDesc`；`session_io` 是唯一 user tensor↔canonical descriptor 边界；**禁止动态 hook/callback**，仅允许闭合 enum/static const table 编译期分发。
   - **〔增补 A-20〕step 并发表达（设备侧重叠，静止部分序）**: 现状 `steps[]` 为扁平有序 + 仅 `SYNC_RANGE`，**无法表达设备侧重叠**，而硬件具备 `DMAStreamMux` 后的对等子引擎（`DMA2DOpEngine`/`NormReduceEngine`/`PointwiseEngine`/`TileTransposeUnit`）与 `CommandRing` 2-cycle 自动派发。定案：
     - `lp_step_t` 增加 `engine_id:u8`（闭合枚举：`TILE`/`DMA2D`/`NORM_REDUCE`/`POINTWISE`/`TRANSPOSE`/`CPU`/`SYNC`）与 `waits_on[]`（该 step 依赖的前序 step 索引列表，**静止**、编译期定死）。
     - 语义：`steps[]` 的**数组顺序 = 提交顺序**；执行器按 `waits_on` 做**静态部分序（DAG）**派发；两个 step 只有在 **不存在传递依赖** 且 **经 A-23 冲突闭包判定无内存冒险** 时才允许重叠（`engine_id` 相同则天然不能重叠——那是资源互斥，不是重叠许可）〔增补 A-23 修订：此处原文为"无 `waits_on` 且 engine 不冲突的 step 允许重叠执行"，**该表述错误且已作废**——引擎互斥只解决资源占用，与内存冒险无关；重叠许可的**唯一**依据是 A-23 的区间冲突闭包〕。`waits_on` 只允许引用**前序**索引、必须无环、被引用 step 必须存在——由 plan validator 校验，违反即 `LITENPU_ERR_BAD_PLAN`。
     - 约束：**禁止**运行时动态构造依赖或动态调度（保持 v6 单版本、无 JIT、可静态校验）；全部 step 无 `waits_on` 时退化为当前全串行语义（退化形态，不是 ABI 版本变更）。
     - 理由：MF-16/17 的"去 staging 双拷贝"与 MF-22 的"group batch"本质是重叠；扁平串行 plan 只能省字节、拿不到时间收益。业界对应物：IREE command buffer barrier、XLA async thunk、TensorRT event。
     - 验收：`test_plan_schedule.py` —— (a) 同一 plan 强制串行与按 `waits_on` 并行派发的**数值结果逐位相等**；(b) 非法 `waits_on`（前向引用/成环/越界/引用缺失）的 plan 干净拒绝；(c) 结构指标"重叠率"见 §5.7；(d) 冲突闭包负向用例（见 A-23）。
   - **〔增补 A-21〕plan 抽象层次定案（tile 级产物，runtime 不推导 geometry）**: 现文档同时要求"runtime 不推导 geometry"与"emitter 将 plan lower 到 `HWTileDesc`"，二者**不可并存**——lower 出的条数等于 `ceil(M/TILE_M)×ceil(N/TILE_N)×ceil(K/TILE_K)`，那正是 geometry 推导。定案：`ExecutionPlan` 为 **tile 级**——tile 划分在 compiler 侧按 bitstream 的 `TILE_M/N/K`、`SIMD_K`、`LANES_N` 完成并冻结，每条 `COMPUTE_HW` step 携带其所属 tile 的 descriptor 模板与 reloc 区间；runtime **只**做 patch / fire / 校验，不计算 tile 数、tail、stride、padding。连带项：产物与硬件的几何绑定见第 8 条〔增补 A-21〕指纹；包体积与 A-06 预算按 tile 级重算（64B/tile 模板 + reloc 条目，`bert_base` 必须实测后填定上限）。
   - **〔增补 A-22〕可定位性与枚举闭包**: (a) `tensors[]`/`steps[]` 必须带 `source_op_index:u16` 与可选 name 引用（指向 package 的 `NAMES` section），使 runtime 错误可报"层 / step / tile"三元组——该字段事后加会改 section 布局，故现在定；(b) `lp_step_kind_t` 列表中的"**等**"必须删除并闭合，P4/P5 期间新增 step kind 即该阶段验收失败（§2 约束 13），唯一放行证据是 §5.8 的覆盖率矩阵测试；(c) plan validator 遇到未知 step kind 必须拒绝（`LITENPU_ERR_BAD_PLAN`），**不得**跳过该 step 继续执行。
   - **〔增补 A-23〕依赖的推导与验证（取代"engine 不冲突即可重叠"）**: 重叠许可必须由**内存区间冲突**决定，而不是由引擎占用决定。定案：
     - `lp_step_t` 增加 `access[]`：`{ buffer_slot:u16, byte_offset:u32, byte_len:u32, mode:u8 ∈ {READ, WRITE, RW} }`；`buffer_slot` 与 A-17 reloc 的 `bo_slot` **同一编号空间**（access 引用的就是 reloc 能 patch 的那些 BO/arena）。`engine_id` 语义收窄为**资源互斥**（同一引擎的两个 step 不得同时活跃），不再承担正确性。
     - **compiler 侧**: `waits_on` 由 arena 区间分析**自动推导**（RAW/WAR/WAW 全覆盖）并写入 plan；凡允许重叠的 step 对，其 `access[]` 区间集合必须两两不相交。
     - **validator 侧**: 独立复核冲突闭包——对任意 step 对 (i, j)，若 j 不在 i 的传递依赖闭包内、且二者允许重叠，则其 `access` 区间不得相交（含 RW 与 READ 的重叠）。违反返回 `LITENPU_ERR_BAD_PLAN` 并报出冲突的 `buffer_slot` 与区间。校验必须**静态、确定性、可在 load 期完成**（interval 排序或 O(n²) 均可，plan 规模有限）。
     - **禁止**: 只写 `waits_on` 而缺 `access[]`；runtime 自行"补一个等待来保险"（会使重叠率失守且掩盖编译期缺陷）。
     - 验收：`test_plan_schedule.py` 增加 (d) 构造"WAW/WAR 冲突但无 `waits_on`"的 plan 必须被拒绝并报出具体 `buffer_slot`；(e) 属性测试：随机 plan + 随机区间，断言"validator 拒绝 ⟺ 存在真实冒险"（不重不漏）；(f) 反向证明：把某真实模型 plan 的全部 `waits_on` 清空后，validator 必须**拒绝**（否则说明依赖是写死的串行，而非被推导出来的）。
   - **〔增补 A-24〕tile 循环内的流水表示（暂存/计算重叠的真正载体）**: A-20 的部分序是 **step 级**，只能表达跨层重叠；主要吞吐来自 **tile 循环内的双缓冲**（DMA 预取 tile i+1 与 compute tile i 重叠），而当前 schema 无任何表示（"双缓冲/预取"只出现在任务描述里）。定案：**compiler 声明、runtime 机械执行**。
     - `lp_step_t` 中 `kind = COMPUTE_HW` 的 step 可携带 `tile_loop { tile_count:u32, pipe_depth:u8, stages[] }`；`stages[]` 有序，每项 `{ engine_id:u8, lag:u8, access[] }`，`lag` 表示该 stage 作用于 tile `i - lag`（0 = 当前 tile，1 = 上一 tile）。`pipe_depth = 0` 表示不平滑（逐 tile 串行，等价当前语义），典型值 `2`。
     - **不展开进 `steps[]`**：展开后实例数为 `tile_count × |stages|`，体积不可接受；`tile_loop` 为**声明式**结构，validator 用"单次迭代 + 深度 K"做静态分析（对任意 tile i 检查 stage 间区间冲突与深度相容性）。
     - runtime 只按 `pipe_depth` 轮转固定 stage、按声明关系推进；**不得**自行决定预取深度、不得重排 stage、不得跨 tile 重新调度（§2 约束 15）。
     - 预算：`pipe_depth` 决定 tile workspace 需求（≈ K × tile 尺寸），纳入 §5.7 与 A-06 的静态池算式；`pipe_depth` 与 tile buffer 份数不相容（如 K=2 却只分配 1 份）必须由 validator 拒绝。
     - 验收：`test_tile_pipeline.py` —— (a) 同一模型在 `pipe_depth ∈ {0,1,2}` 下数值**逐位相等**（深度只影响性能）；(b) 深度与 buffer 份数不相容时拒绝；(c) §5.7 的"重叠率"分 **step 级** 与 **tile 级** 两层统计。
13. **硬切换契约（ADR-0012）**：无 backward compatibility——删除全部 legacy LXSL scheduler/firmware/helper、`LXSLClient`/串口 scheduler parser/transport、旧 job scheduler ABI v2、`software/src`、`software/__init__.py` deprecated helpers（若文件仅剩 legacy helper 则直接删除）、`software/include/litenpu_runtime.h`/`litenpu_scheduler.h`；`setup.py` 不再打包 `software/src`/legacy headers/legacy helper（仅保留生产 `software/pcie_boot_rom/` 及所需 `software/include/litenpu_abi.h`/`litenpu_hal.h`）；无 `--legacy-lxsl`/过渡 LXSL 硬件路径/兼容 shim；legacy URI 别名 `npu_dev://`、`soc://`、`litex://` 在 Phase 3 删除，仅保留 canonical `npu://`（index/BDF 形式）、`baremetal://`、test-only opt-in `mock://`；依赖旧 runtime/LXSL 的 `c_sw`/`migen_sim`/`xsim`/`fpga` harness 路径迁移到新 plan/runtime/mock/emulator 或移除；旧 package v4/v5 不接受、不保留 fallback/fixture，只保留 clean-reject 负向测试。
   - **〔增补 A-04〕删除时机修订**: 第 13 条的删除动作仍然发生在 Phase 4 之前（Phase 4/5 中"已删除"的引用保持不变），但拆为 **Phase 3A（加法，可独立回滚）** 与 **Phase 3B（删除，受门禁约束）**；Phase 3B 不得早于以下两项通过：**R1**（新 plan/mock runtime 最小垂直切片 0-ULP，不链接 `software/src`）与 **R2**（生产 `baremetal://` / `npu://` 路径板级 smoke）。任一项未通过则**保留旧路径可用**，禁止出现"旧验证路径已删除、新路径未验证"的窗口。详见 Phase 3 目标下的拆分说明与 Phase 3B 章节。**〔执行澄清 E-01/E-02〕**: 原 R2 板级前置门禁由无板卡依赖的仿真生产路径 smoke（R2-SIM：R1 + fast sim/host 生产路径 0-ULP）取代；Phase 8 前不做板级测试，板级验证仅 Phase 8 `V-HW-FINAL`；Phase 3B 仅删除 legacy LXSL/`software/src`/旧 headers/aliases/legacy harness paths，v4/v5 接受路径移除与 v6-only parser/emitter 切换在 Phase 4 随完整 v6 compiler+loader 落地。
14. **〔增补 A-17〕重定位契约（descriptor 模板 + `lp_reloc_t`，runtime 只做地址绑定）**:
   - **问题**: `HWTileDesc` 含运行期 BO 地址，编译器无法直接填；若由 runtime 侧的 `cmd/descriptor emitter` 从 plan 语义"lower"出描述符，则 runtime 仍持有 model/op/layout 语义，与 §1.1.4「backend ops 不承载 model/op/layout 语义」及 ADR-0011「runtime 只执行、不推导」冲突。
   - **定案（对齐 TensorRT relocation list / IREE buffer binding）**: compiler 发射**地址无关**的 `HWTileDesc` 模板（地址字段填占位）＋ `lp_reloc_t` 表：`{ template_byte_offset:u32, bo_slot:u16, bo_byte_offset:u32, width:u8 ∈ {32,64}, kind:u8 ∈ {ABS_BASE, BASE_PLUS_OFFSET}, flags }`。`bo_slot` 索引 plan 的 BO/arena 表；模板与 reloc 表都是 v6 section 的一部分，受 CRC/hash/边界/重叠校验。
   - **运行期职责**: runtime 只做 (a) **load 期**解析 reloc 为 `(template_offset, bo_handle, offset)` 并校验 `bo_slot` 越界、宽度合法性、目标字节区间是否落在模板内；(b) **submit 期**按当前 BO 基址 patch；(c) 校验"所有 reloc 已解析"（dangling → `LITENPU_ERR_BAD_PACKAGE`）。runtime **不得**从 `tensors[]`/`steps[]` 重新计算 stride/tail/descriptor 字段。
   - **收益（写入 ADR-0011 的理由）**: package 与设备地址解耦 → 同一 v6 package 可跨进程/跨设备复用，load 后只需重算 reloc；这是 overlay 架构"不重综合 bitstream"在软件侧的对偶。
   - **归属**: emitter 与 reloc 表发射属 **compiler codegen 层（`IMP-COMP`，Phase 4）**；reloc 应用器与 load 期校验属 **runtime（`IMP-RT`，Phase 4 loader / Phase 5 executor）**。Phase 3A 只冻结头/schema（`litenpu_reloc.h` 或 plan schema 字段）+ property test 骨架。
   - **〔增补 A-21 交叉引用〕**: 由于 plan 定为 tile 级（第 12 条 A-21），reloc 表按 **tile 组织**（每 tile 一组模板偏移 + reloc 条目），条目数与包体积随 tile 数线性增长；`lp_reloc_t.template_byte_offset` 必须落在所属 tile 的模板区间内，越界校验按 **tile 边界**而非整段模板执行。
   - **验收**: `test_reloc_contract.py` —— 同一 package 在两个不同 BO 基址下 patch 后执行结果**逐位相等**（地址无关性）；patch 后的描述符与 emulator 参考描述符**逐字节相等**；越界/重复/缺失 reloc 的负向测试全部干净拒绝。

---

## 2. 全局硬性约束

1. **禁止慢速 Python `migen.sim` 大图/多样本**：大/中规模、多分布、多样本只用 `ir/emulator` 与 C mock/新 runtime 测试（`c_sw` 若保留，Phase 3 后必须基于新 plan/runtime/mock/emulator 而非 `software/src`）；RTL 证据用单样本定向 `xsim`；最终板级验证用 FPGA 生产路径。禁止 `--tiers all`；仅在单测中使用小规模 Migen 仿真；依赖旧 runtime/LXSL 的 harness tier 在 Phase 3 迁移或移除。
2. **禁止硬编码绝对路径**：所有新增/修改代码、脚本、测试、文档使用既有环境变量（`LITENPU_BUILD_DIR`、`LITEX_ENV_VIVADO`、`XILINX_VIVADO`、`CC`、`CXX`、`AR`、`PYTHON_BIN`、`LITENPU_SYSFS_PCI_ROOT`、`LITENPU_ORT_LIB`、`LITENPU_ALLOW_MOCK_FALLBACK`、`LITENPU_JTAG_CABLE`、`UART_PORT`、`UART_BAUD` 等）、`env.sh` helpers、`shutil.which` 与相对 `build/`。禁止新增固定设备/系统/工作区路径默认值；已有固定路径默认值在相关 Phase 清理为显式参数或环境变量。
3. **RTL 冻结**：不修改 `core/`、`soc/integration.py`、TileEngine、CommandRing 描述符布局、CSR 地址/字段。除非用户明确批准，任何触及这些文件的 PR 均验收失败；MF-04/05/06/08/09/10/12/13 仅做软件侧诊断/metadata/handoff。
4. **所有生成物写入相对 `build/`**（建议 `build/refactor/...`）；不污染源码树，不提交生成 `.onnx`/`.bin`/日志/Vivado 产物。
5. **一 PR 一类事**：搬迁/拆文件 PR 不改行为；行为/性能修复 PR 不同时大搬家；ABI v6/ExecutionPlan 契约与 legacy 硬删除按 Phase 3 契约/清理 PR、Phase 4/5 行为 PR 分开；每 PR 带对应测试与结构指标前后对比。
6. **验证 agent 独立**：实现者不得担任同阶段验证者；验证 agent 只读；发现问题必须路由给实现/修复 agent，修复后重新验收直到零错误；不得删测试、放宽断言或静默 skip 关闭缺陷。
7. **硬件安全**：默认仅易失 SRAM 加载（`--load`），禁止未经明确要求写 SPI flash（`--flash`）；硬件测试严格串行，禁止并发访问同一 JTAG/串口。
8. **单版本与干净拒绝（取代旧“兼容性/旧 package fallback”约束）**：只支持重构后的唯一 package ABI **v6**；compiler 只产出 v6，runtime/emulator/tools 只接受 v6；旧 v4/v5（及未知/未来版本）在解析前干净拒绝（确定错误，如 `LITENPU_ERR_BAD_ABI`），不保留 v4/v5 接受/fallback 路径或接受 fixture，仅保留旧版本拒绝负向测试。禁止 legacy 支持、过渡 LXSL 路径与 `--legacy-lxsl`；canonical URI 仅 `npu://`（index/BDF）、`baremetal://`、test-only opt-in `mock://`，legacy 别名 `npu_dev://`/`soc://`/`litex://` 在 Phase 3 删除（按 A-00 指 Phase 3B）。public API/UAPI/backend vtable 等契约仍各自版本化（独立版本矩阵保留，按各自规则干净拒绝不兼容版本）；opensource 安装可验证（无本地机器路径依赖、无 legacy 模块）。**〔执行澄清 E-02/E-04 实施分界；E-09 clean-build〕**：Phase 2 保留当前 v5 baseline 测试（历史基线，不构成旧版本兼容承诺）；Phase 3A 交付 v6 schema/validator + v4/v5 clean-reject 负向测试；Phase 3B 删除 legacy/别名及 legacy-only 测试/fixture/兼容 shim/baseline 例外/过时兼容文档（A-07 替代 green 前提；不删 v4/v5 接受路径）；Phase 4 随完整 v6-only compiler+loader 移除 v4/v5 接受路径/旧 reader/fallback/接受 fixture 并完成端到端 clean-reject；旧 bitstream/旧 package/旧编码不要求兼容，当前 bitstream↔当前 package 仅由 `feature_mask`/`required_features`/`hw_geometry` 配对并确定性拒绝不匹配；目标 Phase 8 前达成 v6-only。
9. **〔增补 A-05〕独立 oracle 冻结（禁止并入共享实现）**: 0-ULP 的可信度来自**多个独立实现互证**。`compiler/emulator.py`（numpy 实现，2576 行）+ 冻结 golden 语料是 Phase 4/5 的验收基准，必须满足：(a) **不得** import 或复用 Phase 5 的 `driver/common/layout/` primitives、cmd/descriptor emitter；(b) 期望值**不得**由 compiler 共享 layout 代码生成——golden 语料的期望值由 numpy oracle 生成一次并冻结到 `test/golden/`，更新必须走显式 re-freeze PR + 人工复核；(c) Phase 3B 删除 `software/src`（C 参考实现）后，numpy oracle 成为唯一独立实现，`V-SIM-P4` / `V-SIM-P5` 必须保留并报告其对照结论。**禁止**以"runtime 与 emulator 共用 layout 代码所以结果一致"作为通过证据。
10. **〔增补 A-06〕plan / descriptor 资源预算**: `ExecutionPlan` 的 `tensors[]` / `steps[]` 落在 package 并常驻内存，bare-metal / RV32 静态池场景是**新增**开销。要求：代表性模型（`resnet18` / `mobilenetv3_small` / `bert_base`）的 plan 字节数、descriptor 数、step 数纳入 `tools/capture_structural_baseline.py` 结构基线并设**硬上限**；裸机 profile 必须给出静态池容量算式与最坏用例；超预算视为该阶段验收失败（**不是**"后续优化项"）。
11. **〔增补 A-07〕破坏性删除门禁**: 任何"删除 + 替代"型 PR，必须同 PR 或前置 PR 提供**可执行的替代路径 + 通过证据**；`ORCH` 在合并删除前确认替代路径的测试在 `experimental` 上为绿。禁止"先删后建"。本条覆盖 Phase 3B 与 Phase 8 的全部清理项。
12. **〔增补 A-08〕性能/结构项必须有数值目标**: MF-14/15/16/17/22/23/24/25 等性能项，出口条件不得只写"改善"。执行前由 `ORCH` 依据 P0 baseline 填定目标（cycles / GOPS / copy-passes / alloc 次数 / BO 数 / ioctl 次数）；**未填目标 = 门禁未定义 = 该阶段不可 PASS**。目标表与填法见 §5.7。
13. **〔增补 A-22〕step kind 闭包**: `lp_step_kind_t` 在 Phase 3A 冻结后即为**闭合集合**；P4/P5/P6/P7 期间新增 step kind 视为该阶段验收失败（需重开 ADR 修订并显式记录，不得顺手加）。唯一放行证据是 §5.8 的覆盖率矩阵：`test/model_matrix` 的每个算子必须能表达为既有 step 序列。
14. **〔增补 A-20〕plan 编写的并发纪律**: 编译器生成的 `steps[]` 必须显式声明 `engine_id` 与 `waits_on`；缺省 `waits_on` 表示"依赖上一个 step"（保守串行），**不表示"可任意并行"**。runtime 侧禁止插入隐式同步或隐式并行（不得"顺手合并"相邻 step，也不得为省事全串行化——后者会使 §5.7 的重叠率目标失守）。
15. **〔增补 A-23/A-24〕依赖与流水的所有权**: 依赖关系（`waits_on`）、并发许可、tile 循环的 `pipe_depth` 与 stage 结构**全部由 compiler 决定并写入 plan**；runtime 只机械执行与静态校验。禁止 runtime 侧调整深度、重排 stage、补插等待，也禁止在 runtime 里出现任何"为安全起见串行化"的降级开关（如需降级排障，必须是显式的 test-only 编译开关并在报告中标注）。**〔E-07/ADR-0013/0011 修订〕** 冻结 HW ABI v3 下执行语义为按 plan 数组序在单核 in-order `CommandRing` 机械提交/执行，`engine_id` 仅资源分类、`waits_on`/`access[]` 为静态安全/顺序依赖；`overlap_potential_ratio` 仅诊断，`pipe_depth>0` capability-gated 确定性拒绝；本条“防止全串行降级”按冻结 ABI v3 能力解释，§1.3 冻结基线语义由 ADR-0011/0013 修订承载，本计划仅记录阶段任务/门禁。

---

## 3. Agent 角色与验收闭环

### 3.1 Agent 角色表

| Agent ID | 职责 |
|---|---|
| `ORCH` | Orchestrator：拆分/派发任务、冻结候选 commit、汇总验证、路由缺陷、阶段门禁；不直接改代码 |
| `IMP-BUILD` | 构建、source manifest、`setup.py`/打包、目录/文档/legacy 硬删除与清理、路径卫生 |
| `IMP-ARCH` | 架构契约、public/internal 头、ABI/package/plan/UAPI/capability spec、ADR/文档 |
| `IMP-COMP` | compiler frontend/pass pipeline（含 `layout_normalize`/plan builder 契约）、geometry/capabilities、diagnostics、packer |
| `IMP-RT` | `driver/common` runtime core（device/model/session/runner/slot/BO/cmd/fallback/weight pack/profile、plan validator/executor）与 pure layout primitives 模块（与 `IMP-COMP` 共同契约） |
| `IMP-RTL` | 仅 H1-H3 阶段（ADR-0014 有限授权）：实现 HW-1/HW-2/HW-3 最小 RTL 使能器（`core/` 目标模块、`frontend/dma.py` 等授权表面），遵守 Hn-DR 冻结的当前代能力位/描述符/编码与单样本定向 xsim 纪律（E-09 clean-build，不保留旧 reserved-bit 语义/旧 bitstream 行为）；不包含多引擎/异步调度器 RTL |
| `IMP-ADP` | ONNX Runtime / ExecuTorch runtime adapter 与 partitioner |
| `IMP-PLAT` | Linux backend、kernel core/bus、UAPI、bare-metal backend/main、Boot ROM (`software/pcie_boot_rom`) 集成 |
| `IMP-TEST` | test harness、回归测试、布局代数/plan 契约测试、profiling/CI/结构指标工具、测试 fixture |
| `V-STATIC-Pn` | 第 n 阶段静态代码验收 agent（只读，逐 diff/逐文件正确性/有效性/逻辑检查） |
| `V-SIM-Pn` | 第 n 阶段仿真/主机测试验收 agent（只读，执行快速测试矩阵并审查 skip） |
| `V-HW-FINAL` | 最终硬件验收 agent（Phase 8 执行板级测试，也负责硬件缺陷复验） |

### 3.2 每阶段验收协议（强制）

1. 各 `IMP-*` 完成本阶段任务，提交变更摘要、受影响文件、测试证据（命令/日志路径）、遗留项。
2. `ORCH` 冻结候选 commit，启动两个独立验证 agent：
   - **`V-STATIC-Pn`**：完整静态检查——正确性、有效性、逻辑、边界/依赖规则、ABI/所有权、RTL 冻结、无绝对路径、打包/文档一致性、测试断言有效性（不是空壳/放宽）；输出缺陷列表（ID、严重度、`file:line`、期望 vs 实际、复现方式）。
   - **`V-SIM-Pn`**：在 `build/refactor/verify/Pn/` 下执行本阶段快速测试矩阵并保存日志/JSON；检查 0-ULP、负向/损坏输入、构建配置、工具缺失 skip 情况。RTL 证据仅单样本定向 xsim；禁止慢速大图 `migen.sim`。
3. 若存在任何问题、bug、缺陷：
   - `ORCH` 按模块路由给对应 `IMP-*`（跨模块可创建 `FIX-Pn` agent）；
   - 修复者补回归测试并修复；
   - 重新交给验证 agent 复验；循环直到零错误；涉及跨模块修改时静态与仿真验证都需重跑。
4. 验证 agent 不得自行修改代码；不得通过删减测试/放宽断言/忽略 skip 关闭缺陷。
5. 阶段报告必须由 `V-STATIC-Pn` 与 `V-SIM-Pn` 同时 PASS 后，`ORCH` 才能进入下一阶段。Phase 8 增加 `V-HW-FINAL`，其结果必须为 PASS（无板卡/无工具时只能 `BLOCKED`，不能视作通过）。

> **〔2026-12-16 用户裁定〕测试经济性与 test-agent 纪律（所有后续 Phase 强制执行）**：
> - **禁止跨 agent / 跨步骤重复跑同一测试**：若测试覆盖的文件/目标自上次 green 以来未改动，后续 agent 不得重跑该测试，只能引用已有日志/报告并记录覆盖文件 hash 或 diff 范围。
> - **各 `IMP-*`/迁移 agent 只做最小受影响测试**：仅允许对本次修改涉及的目标运行一次必要的快速测试并落盘日志；不得在实现/迁移过程中反复跑整套 suite 或对每个 WP 派发独立 test-only agent。测试文件迁移尽量并入实现/迁移工作包，避免无必要地膨胀 agent 数量与并发。
> - **阶段末统一验证**：完整/矩阵级测试只在 Phase 收尾由 `V-STATIC-Pn`/`V-SIM-Pn` 执行一次。`V-SIM-Pn` 必须先从“测试目标 → 最后一次 green 日志 + 覆盖文件/hash”证据登记表出发：对未改动覆盖文件的测试复用既有 green 证据（报告标注 reused-with-hash），只 fresh 运行被后续改动影响的测试以及本阶段尚未在最终树 fresh 跑过的硬门禁命令；严禁把覆盖文件已改动的旧日志当作 fresh。
> - **修复后 delta 复验**：缺陷修复只重跑被修复文件影响到的测试/门禁，并对未变路径继续复用证据；仅当跨模块修改触及未覆盖路径时才扩大复验范围。
> - **报告义务**：每份阶段验证报告必须列出 fresh 运行项、reused-with-hash 项（含日志路径与覆盖文件/hash）以及未运行/跳过原因，禁止把缺失工具/板卡造成的 skip 或 reused 证据冒充 fresh PASS。

---

## 4. 分阶段执行计划

> **Phase 顺序（重编号后）**: Phase 3（Tensor/Layout 契约、ExecutionPlan 与 hard cutover）是 Phase 2 契约冻结后的强制门禁；Phase 3 完成后，Phase 4（compiler）与 Phase 5（runtime core）可在契约/接口冻结基础上并行推进（ABI v6/plan schema 写入与 loader/runner 行为 PR 需串行合并以免破坏契约）；Phase 6 adapter、Phase 7 kernel/backend/bare-metal 按依赖推进；**〔E-08/ADR-0014〕** Phase 7 之后、Phase 8 之前依次执行 **Phase H1 → Phase H2 → Phase H3**（有限 RTL 使能器，每相设计评审/能力冻结先行、独立提交可回滚、`V-STATIC-Hn`/`V-SIM-Hn`、无板级测试）；Phase 8 收尾与最终硬件验收（覆盖当前 ABI v3 执行语义 + H1-H3 生产路径）。每阶段可独立回滚〔增补 A-11 修订：**Phase 3B（legacy 硬删除）为例外**——回滚需 `git revert` 删除提交并重跑 R1 + R2-SIM（E-01 取代原 R2 板级门禁）证明恢复后的当前树路径仍可用；Phase 3A 与其余阶段保持可独立回滚；**〔E-08/E-09 clean-build〕Phase H1/H2/H3 每相独立回滚 = revert 当前树对应提交并 clean rebuild（不承诺旧 bitstream/旧 package 仍可运行）；关闭/缺失能力位时当前树给出确定性 compile/load 诊断或显式 CPU fallback（无旧编码 fallback）**〕。另〔增补 A-10；E-01/E-02 修订〕：Phase 3 拆分为 3A（加法）/ 3B（删除），3B 受 R1（新 plan/mock runtime 垂直切片 0-ULP）与 **R2-SIM**（仿真/主机生产路径 smoke，无板卡依赖）门禁约束，未通过时**不得**启动 3B；**Phase 8 前不做任何板级测试**（板级仅 Phase 8 `V-HW-FINAL`）；v4/v5 package 接受路径移除+v6-only parser/emitter 切换在 Phase 4 随完整 v6 compiler+loader 落地（3B 只删 legacy，含 legacy-only 测试/fixture/兼容 shim/baseline 例外/过时兼容文档；E-09）。H1-H3 不是 Phase 3B/4/5/6/7 的前置门禁（其软件侧能力门控/确定性诊断或显式 CPU fallback 在软件阶段完成，无旧编码 fallback）。

### Phase 0 — 基线、护栏与 MF-01/02 收口（预计 3–5 天）

**目标**: 建立干净基线、验证 `bab8e47` 已有修复、建立架构/ABI/结构性能护栏。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-BUILD` | 逐项分类未跟踪文件并落实：`build.sh`/`opencode1.json`/`test/profiling/reports/` 忽略，`test/onnx_models/manifest.json` 作为基线元数据跟踪，MF-03 测试移至 `build/refactor/drafts/` 移出 canonical discover；建立干净基线 commit（纳入 `.gitignore` scoped 反忽略的 `doc/` 与 `manifest.json`）；盘点 production/legacy/optional 路径与 entrypoint | 干净基线 commit；路径盘点清单；文档跟踪策略（`doc/` 已 unignore 待提交） |
| `IMP-RT` | 独立验证 MF-01 descriptor 分离（static/heap/mock 路径；kernel 独立 `npu_graph` 路径单独检查）；验证 MF-02 entry PAD/prepack；补齐重复运行/baked hybrid/prepack 边界测试（如缺） | MF-01/02 验证与回归测试 |
| `IMP-TEST` | 已交付：`tools/check_layers.py`（Python/C/legacy/absolute-path 规则与窄基线例外）、`test/test_architecture_boundaries.py`、`test/test_perf_structures.py`、`tools/capture_baseline.py` + `tools/capture_structural_baseline.py`（ABI/package/LOC 与结构/家族 baseline，输出到 `build/refactor/baseline/{baseline,structural_baseline}.json`，脚本可复现）；harness CLI 已增加禁止大图/多样本 `migen_sim` 保护与 `test/README.md` 警告；旧 `test/profiling/reports/` 不作为基线 | 架构 lint、deterministic baseline JSON、测试保护与文档 |
| `IMP-ARCH` | 编写初版 `doc/ARCHITECTURE.md`、ADR 模板与 RTL 冻结 ADR；明确文档纳入跟踪方式 | 初始架构/ADR 文档 |
| `V-STATIC-P0` | 检查 MF-01/02 逻辑与路径覆盖；检查保护性测试真实有效（非空壳/未 allow-all）；检查基线脚本可复现；检查无绝对路径、无 RTL 修改；检查 `doc/` 文档跟踪策略 | 静态验收报告 + 缺陷列表 |
| `V-SIM-P0` | 运行 MF01/02 测试、现有 compiler/emulator/c_sw 快速 0-ULP 回归、架构边界测试、baseline 生成；记录 skip；禁止大图 `migen.sim`；确认 canonical discover 不再被未跟踪 MF-03 测试破坏 | 仿真验收报告 + 日志 |

**出口条件**: 干净基线；MF-01/02 测试全绿；guardrail/baseline 可执行；跨层例外有清单；任何未通过项已修复复验。

---

### Phase 1 — Legacy 隔离与 backend/build 裁剪（预计 1–2 周）

> **Superseded note（Phase 3 硬切换，ADR-0012）**: 本节记录的是已完成的 Phase 1 历史隔离/裁剪结果；其中“legacy 仅隔离并保持过渡链路可用/标记 deprecated 待后续迁移”的陈述已被 Phase 3 硬切换取代。Phase 3 直接删除全部 legacy LXSL/`software/src`/旧 runtime/scheduler 头/helper/旧 job scheduler ABI v2，无 `--legacy-lxsl`/过渡 LXSL 硬件路径；仅保留 production `software/pcie_boot_rom/` 与所需 `software/include/litenpu_abi.h`/`litenpu_hal.h`；legacy URI 别名 `npu_dev://`/`soc://`/`litex://` 在 Phase 3 删除，canonical 仅 `npu://`（index/BDF）、`baremetal://`、test-only opt-in `mock://`。原 Phase 1 的 `V-STATIC-P1`/`V-SIM-P1` 标签与已完成状态不变。

**目标**: 降低生产代码/构建面，先解耦依赖再隔离旧栈，保持过渡期硬件验证可用（历史目标；过渡链路保留已被 Phase 3 取代）。

**结构实现结果（已落地，按当前仓库状态核对；legacy 隔离/过渡部分标注见上）**:
- Backend 策略（ADR-0004；URI 别名部分被 ADR-0012 修订）: Linux 生产仅保留 `driver/backends/backend_npu_dev.c`（`npu://`、`npu_dev://`、`npu://<index/BDF>`；**Phase 3 后续删除 `npu_dev://` 别名，仅 canonical `npu://` index/BDF**）；`driver/backends/backend_linux_uio.c`（`uio://`/`linux_uio://`/`devmem://`）与 `driver/backends/backend_pcie.c`（`pcie://`/`pcie_linux://`）已**直接删除**（非可选开关），其注册/工厂声明/weak hooks/自动探测项/帮助文案同步移除；裸机 `backend_baremetal.c` 保留，规范 URI `baremetal://`，`soc://`/`litex://` 作为历史别名在 `driver/common/litenpu_bo.c` 汇聚到同一 ops 表（**Phase 3 删除这两个别名，仅 canonical `baremetal://`**）；`backend_mock.c` + `mock_tile_exec.c` 仅测试/bench 通过 `LITENPU_ENABLE_MOCK_BACKEND=1` 显式编译并注册，默认生产库不包含、不注册 `mock://`。
- Source manifest: `driver/sources.mk` 已新增并作为 common/backend/kernel shared 源列表的唯一 manifest；`driver/Makefile`、`demo/baremetal/Makefile`、`driver/kernel/Makefile` 已 include 消费；`demo/pcie_linux/Makefile` 将其列为 driver 依赖并继续委派 `driver/Makefile`；`setup.py` 的 `litenpu.driver` package_data 已包含 `sources.mk` 并有护栏测试。`driver/Makefile` 已使用按模式分离的对象目录（`obj`/`obj_mock`）与模式 stamp，保证同一 `OUT_DIR` 不 `clean` 切换 `LITENPU_ENABLE_MOCK_BACKEND` 时 `.a/.so` 与 `linux_backends_init.o` 均匹配当前模式。test/profiling C 构建列表仍保留显式 test-only 列表，待后续迁移。
- Legacy LXSL 隔离（**历史状态，已被 Phase 3 硬删除取代**）: Phase 1 曾将固件从 `test/baremetal_lxsl/firmware/` 迁移到 `firmware/legacy_lxsl/firmware/`（旧 `test/baremetal_lxsl/` 已移除）；构建 helper 从 `software/__init__.py` 迁移到 `deploy/legacy_lxsl.py`；`software/src` 曾标记 deprecated 并保留至 Phase 4 迁移。**Phase 3 硬切换**：直接删除 `firmware/legacy_lxsl/`、`deploy/legacy_lxsl.py`、`software/src`、`software/__init__.py` deprecated helpers、`software/include/litenpu_runtime.h` 与 `litenpu_scheduler.h`，以及 LXSLClient/串口 scheduler parser/transport、旧 job scheduler ABI v2 与 deploy/bench/harness LXSL 路径；无过渡 shim/无 `--legacy-lxsl`。仅保留 production `software/pcie_boot_rom/` 及其依赖的 `software/include/litenpu_abi.h`/`litenpu_hal.h`。`doc/COMPATIBILITY.md` 第 4 节已改写为 Phase 3 hard removal/no transitional 契约。
- 文档与打包: 新增 `doc/adr/0004-backend-uri-policy.md`、`doc/COMPATIBILITY.md`；更新 `doc/ARCHITECTURE.md`、`doc/PRODUCTION_INVENTORY.md` 与本节。`docs/api_software.md`、顶层 `README.md`、test/profiling 与 driver/demo 文档/帮助文案中已删除 backend/旧 URI 的遗留引用，Phase 1 测试/文档清理已收口；DTS 文档已统一为单个合并 `litex,npu` 节点；权威文档无绝对路径。
- Adapter/示例: `adapters/onnxruntime/litenpu_ort_custom_op.c`、`adapters/executorch/litenpu_et_backend.cpp`、`driver/tools/litenpu_diag.c`、`driver/common/litenpu_session.c`、`demo/README.md`、`demo/pcie_linux/*`、`demo/riscv_linux/*` 自动探测/帮助文案已更新为 `npu://`/`baremetal://`，mock 标注为 opt-in 测试构建；host POST `demo/app_common/post_host_main.c` 默认 URI 已改为生产安全的 `npu://`（帮助明确 `mock://` 需显式 `--uri mock://` 与 mock-enabled library）；`demo/zynq_linux/build.sh`/`demo/pcie_linux/build.sh` 已透传 `LITENPU_ENABLE_MOCK_BACKEND`；行为保持兼容。

| Agent | 任务（Phase 1 更新） | 交付物 |
|---|---|---|
| `IMP-BUILD` | 已解除 `software/__init__.py` 和 `setup.py` 对 `test/baremetal_lxsl/firmware` 的生产包依赖；历史隔离动作：固件隔离至 `firmware/legacy_lxsl/firmware/`，helper 移至 `deploy/legacy_lxsl.py`，标记 `software/src` deprecated（**Phase 3 硬删除取代该隔离**：上述 legacy 路径/helpers/headers 全部删除，不打包/不保留过渡）；保留 `software/pcie_boot_rom` 与 `software/include/litenpu_abi.h`/`litenpu_hal.h`；新增 `driver/sources.mk` 并加入 `setup.py` `litenpu.driver` package_data；`driver/Makefile` 模式切换构建正确且由护栏测试覆盖；`setup.py`/`test/README.md`/权威文档/`docs/api_software.md`/`README.md` 已更新 | legacy 解耦与历史隔离（已完成；后续删除归 Phase 3）、source manifest、打包/文档更新 |
| `IMP-PLAT` | 已使默认 Linux 构建仅含 `backend_npu_dev.c` + Linux platform glue；按 ADR-0004 删除 `backend_linux_uio.c`/`backend_pcie.c` 及注册/头声明/weak hooks；`backend_mock.c` 仅 `LITENPU_ENABLE_MOCK_BACKEND=1` 测试/bench 可见；裸机 `baremetal://` + `soc://`/`litex://` 历史别名汇聚同一 ops（**Phase 3 删除别名，canonical 仅 `npu://`/`baremetal://`/opt-in `mock://`，见 ADR-0012**）；注册集中在 `linux_backends_init.c`（完整 versioned registry 留 Phase 2） | 精简默认构建与显式 opt-in mock / 删除 legacy backend |
| `IMP-ADP` | 已更新 adapter/demo/driver/common 对自动探测列表、legacy URI 与 opt-in mock 的引用（行为不变；legacy 别名在 Phase 3 删除）；host POST 默认 URI 改为生产安全 `npu://`；driver/help 设备节点路径文案清理完成 | 调用点更新 |
| `IMP-TEST` | 更新 harness/bench/deploy 引用与 `test/README.md` 文件地图/tier 说明；新增/完成 source-list 一致性检查、legacy 引用检查、构建变体/模式切换/打包资源护栏测试；已清理已删除 legacy backend/`test/baremetal_lxsl` 的旧测试引用；Phase 1 曾保留并验证过渡期硬件验证路径（**Phase 3 硬删除其后不再保留过渡路径，迁移/移除旧 harness tier**） | 测试与文档更新（清理完成；过渡路径后续删除） |
| `V-STATIC-P1` | 生产代码无 LXSL/旧调度器引用；`pcie_boot_rom` 保留且头依赖清晰；source manifest 唯一且与 Makefile/setup.py 一致；无绝对路径；无 RTL 修改 | 静态验收报告 |
| `V-SIM-P1` | 构建矩阵：默认/可选 Linux 用户态库、host mock/test 构建、bare-metal RV32 交叉编译检查、受影响 compiler/emulator/c_sw 0-ULP；记录 skip；不使用大图 `migen.sim` | 仿真验收报告 |

**出口条件（历史 Phase 1 出口；legacy/过渡语句已被 Phase 3 硬切换取代）**: 默认生产构建不含 LXSL/重复 scheduler/legacy backend；Phase 1 完成时旧路径仅显式测试/legacy 开关使用、硬件验证过渡路径可用；所有目标可编译；文档明确 production/test/legacy 边界。**Phase 3 修订后目标状态**：无 legacy 开关/过渡路径，legacy LXSL/`software/src`/旧 headers/别名/legacy harness paths 在 Phase 3B 删除（保留 `software/pcie_boot_rom/` 与 `software/include/litenpu_abi.h`/`litenpu_hal.h`），v4/v5 接受路径在 Phase 4 随 v6-only compiler+loader 切换移除并 clean-reject（E-02）；仅保留生产 `npu://`/`baremetal://` 路径与 test-only opt-in `mock://`。

---

### Phase 2 — 契约与状态所有权定稿（预计 1–2 周，拆文件硬前置）

**目标**: 定义边界/接口/语义，避免拆完仍耦合。**Phase 2 修订（ADR-0011/0012 + E-03）**：不冻结 legacy/v4-v5 兼容；Phase 2 契约与新增 Phase 3 tensor/layout/ExecutionPlan/v6-only/hard-cutover 契约一致，旧 §1.3 中 v4/v5/v6 兼容矩阵、legacy 隔离/过渡与旧 ABI 条款均被取代（历史交付文本保留并标注）；**Phase 2 冻结公开 opaque `litenpu_context_t` handle typedef + ADR-0007 完整 API shape/thread-safety matrix（完整行为 Phase 5）**；A-03 spec 生成器（`spec/` + `tools/gen_contracts.py --check` + tamper test）为 Phase 2 出口交付物。

**契约冻结与当前实现状态（Phase 2 文档/ADR 交付，按当前仓库核对；受 ADR-0011/0012 修订的条目见标注）**:
- **已落地的契约文档**（`doc/`、`doc/adr/` 权威文档；Phase 2 文档收口已完成，不改生产代码/测试）:
  - `doc/adr/0005-public-api-and-internal-headers.md`: `litenpu.h` 仅稳定高层 API；`litenpu_linux_init()` 声明移入内部 `litenpu_linux.h`、符号保留导出 + 运行时自动注册；内部头按 `types/backend/package/session/runner/bo/cmd/scheduler/profile/context` 组织；仅公开头安装；public struct 布局/保留字段策略；公开 opaque `litenpu_context_t` typedef（Phase 2 出口要求）；自包含 C/C++ 编译测试。
  - `doc/adr/0006-backend-ops-contract-and-registry.md`: `litenpu_backend_ops_t` 版本化 vtable/编译期契约、完整 ops 语义覆盖（init/open/close/caps/alloc/free/import/export/map/unmap/sync_range/submit/wait/fence/poll/cancel/reset/stats/error）、显式 link-time registry（去除散落 weak 发现为目标的迁移）、独立 backend 错误命名空间 `-1000..-1999`、kernel delegation 信任边界、mock 仅 opt-in；当前树 v1 12-slot 布局/static assert 已落地，完整 ops/registry 行为 Phase 2/5。
  - `doc/adr/0007-context-ownership-and-threading.md`: `litenpu_context_t` = 公开 execution context（`slot` 仅内部实现名、`runner` 内部 plan executor）；device/model/session/runner/slot 上下文所有权/生命周期、模型 load 后不可变、baked/stream descriptor 分离/引用计数/pin/orphan、async/batch/multi-step/fence 顺序、超时/取消/错误传播/销毁在途语义、每对象线程安全矩阵与目标测试名、context 间并发安全/同 context 并发返回 `LITENPU_ERR_BUSY`/无显式 stream、session 作为 1-context 稳定糖、`copy_pkg_blob` 生命周期区分、隐藏全局（`g_static_*`/`preferred_core`）迁移、bare-metal static vs hosted hooks 两 profile 及 `getenv`/weak hooks 迁移。
  - `doc/adr/0008-allocator-bo-and-range-sync.md`: runtime metadata pool、device/BO memory allocator（对齐/OOM/容量/map/import/export/cache 属性/DMA）、context/slot workspace arena suballocator、`litenpu_bo_sync_range` 精确范围与 backend coherency 契约、in-flight pinning、model load 设备内存准入（A-22，含多模型驻留预算/回收/mmap 复用）、static vs hosted 容量配置。
  - `doc/adr/0009-kernel-uapi-validation-and-bus-ops.md`: UAPI version/query/size/reserved/fixed-width/32-64 位布局快照、kernel 对 descriptor/BO handle/地址范围校验的信任边界（不含 model/session/runner/compiler 语义）、最小共享 descriptor/validation 契约、窄 bus ops（probe/map/irq/dma/h2c-c2h/reset/cache/MSI）、user/kernel 头一致。
  - `doc/adr/0010-package-plan-diagnostics-and-abi-versioning.md`（**已由 ADR-0012 修订为 v6-only/no v4-v5 fallback，并由 ADR-0011 补充 ExecutionPlan/tensor layout/quant 契约**）: 独立版本矩阵（public C API/package ABI **v6-only**（当前树 v5 基线为历史；v4/v5 干净拒绝；实施分界见 E-02：Phase 3A schema/validator + clean-reject 负向测试、Phase 4 实际切换移除接受路径）/plan+`CompileDiagnostics` schema v1/backend vtable/kernel UAPI/HW descriptor+CSR）、compiler/runtime 冻结计划职责划分（runtime 不再推导 geometry/layout）、`common.py` 与 `compiler/geometry.py`/`capabilities.py`/`diagnostics.py` 契约 API、A-03 单一 geometry/capabilities 常量 spec 生成器（Phase 2 出口交付物）、v6 section directory/TLV 承载 ExecutionPlan/tensor layout/quant/reloc + 常量 section 约束（bounds/overlap/hash/CRC、旧 v4/v5 clean reject、区分 constant-fold/zero-weight GEMM 拒绝与合法全零权重）；**`CompileDiagnostics` 派生 ratio（`effective_ratio`/`padded_ratio`/`padding_ratio`/`padded_to_effective_ratio`）为计算属性，不得序列化，`from_dict` 必须拒绝**（当前 `compiler/diagnostics.py` **已对齐**：`to_dict` 不再包含派生 ratio、`from_dict` 明确拒绝；`test_capability_matrix.py` 10/10 通过守护回归）。历史 Phase 2 文本中的 v4/v5 接受/fallback 与旧 reader 兼容要求已作废。
  - **Phase 3 新增/修订契约 ADR**（已在 Phase 2 文档收口中落盘，供 Phase 3A 冻结/验证）:
    - `doc/adr/0011-tensor-layout-execution-plan-contract.md`: canonical tensor/layout 契约 `lp_tensor_desc_t`/`lp_layout_kind_t`/`lp_quant_desc_t`/memory spans、不可变 compiler-emitted tile 级 `ExecutionPlan`（`tensors[]`/有序 `steps[]`/closed `lp_step_kind_t`/memory-plan/diagnostics）、address-free `HWTileDesc` 模板 + `lp_reloc_t`、单 plan 基数（`LITENPU_ERR_PLAN_COUNT`/`PLAN_DIRECTORY` 预留）、`engine_id`/`waits_on[]`/`access[]` 冲突闭包、声明式 `tile_loop{tile_count, pipe_depth, stages[]}`、`source_op_index`/`NAMES`、compiler `layout_normalize` pass + plan builder 冻结全部 layout/stride/tail/padding/prepack/quant、纯 layout primitives 模块（`driver/common/layout/`，typed deterministic side-effect-free API）、`session_io` 唯一边界、禁止动态 hook/callback（仅闭合 enum/static const table），v6-only 集成；Phase 3A 仅 skeleton/property/validation/boundary lint，完整行为在 Phase 4/5。
    - `doc/adr/0012-hard-legacy-removal-and-single-package-abi.md`: hard cutover 无 backward compatibility；单版本 package ABI v6 only（v4/v5 clean reject；E-02：Phase 3B 只做 legacy 硬删除，v4/v5 接受路径移除+v6-only parser/emitter 切换在 Phase 4 随完整 v6 compiler+loader 落地）；Phase 3B 硬删除 legacy LXSL scheduler/固件/helper/LXSLClient/串口 scheduler parser/transport/job scheduler ABI v2/`software/src`/旧 runtime+scheduler headers/旧别名/legacy harness paths，无 `--legacy-lxsl`/过渡硬件路径；仅 canonical URI `npu://`（index/BDF）、`baremetal://`、test-only opt-in `mock://`；保留 `software/pcie_boot_rom/` 与 `software/include/litenpu_abi.h`/`litenpu_hal.h`；Phase 3B 门禁由 R1 + R2-SIM 仿真生产路径 smoke 构成（E-01，无板卡依赖；板级测试仅 Phase 8 `V-HW-FINAL`）。
  - `doc/adr/0003-docs-and-legacy-tracking.md`、`doc/adr/0004-backend-uri-policy.md`（修订/被取代说明：legacy 隔离→Phase 3B 硬删除；URI 别名 Phase 3B 删除）。
  - `doc/ARCHITECTURE.md`、`doc/COMPATIBILITY.md`、`doc/PRODUCTION_INVENTORY.md` 已同步更新契约矩阵、版本支持矩阵、header/module 契约、tensor/layout/ExecutionPlan 设计、Phase 3 硬切换契约与重编号后的阶段清单；`docs/api_software.md` 与 `demo/riscv_linux/README.md` 已修复过时头路径/内部 API 表述。
- **当前树中已核对落地的 Phase 2 文件（属其他实现 agent 的并行工作，非本文档 agent 修改）**:
  - `compiler/geometry.py`（`GeometryRules`/`geometry_for_hw`/`validate_geometry`、W4 group rules 等，含 geometry edge 修复）、`compiler/capabilities.py`（`FeatureBit`/`OperatorCapability`/`FUSION_REQUIREMENTS`/`required_feature_for_op`/`operator_supported` 等，现有 lowering 谓词惰性包装，含 fused-LUT 规则修复）、`compiler/diagnostics.py`（`SCHEMA_VERSION = 1`、`ExecutionClass`、`LayerDiagnostic`、`CompileDiagnostics`、`summarize_layers`/`summarize_diagnostics`/`validate_diagnostics`；仅契约 scaffolding，不改 CLI/包 metadata 输出）；`compiler/__init__.py` 导出 `geometry`/`capabilities`/`diagnostics`；`test_capability_matrix.py` 10/10 通过验证契约。**当前 `diagnostics.py` 已按 ADR-0010 对齐：派生 ratio 仅在 summary/属性计算，不出现在 `to_dict`，`from_dict` 明确拒绝**（已核对）。
  - `spec/capability_geometry.json` + `tools/gen_contracts.py` + 生成物 `compiler/_contract_gen.py`、`driver/include/internal/litenpu_capability_gen.h`、`driver/kernel/include/uapi/litenpu_contract_gen.h` 已落盘；`python3 tools/gen_contracts.py --check` 当前退出码 0；`test/test_abi_compat.py::test_09_contract_generator_check_and_tamper_gate` 与 `test/test_capability_matrix.py::test_06_spec_generator_single_source_and_tamper_gate` 均覆盖 tamper 反向测试并通过（`test_abi_compat.py` 10/10、`test_capability_matrix.py` 10/10，combined 20/20 全绿）。
  - `test/test_abi_compat.py`（10/10 通过）覆盖 public header 自包含 C/C++ 编译、ABI 快照、`litenpu_context_t` typedef、`litenpu_linux_init` 移除/自动注册、符号导出、内部头组合、backend ops/profile 契约、当前 v5/v4 package 接受与损坏拒绝、A-03 `--check`/tamper 反向测试；`test/test_capability_matrix.py`（10/10 通过）覆盖 geometry/capabilities/diagnostics/spec/contract boundaries（含 fused-LUT/geometry edge 与跨语言常量、RTL 只读对照）。
  - `driver/include/litenpu.h`：移除 `litenpu_linux_init()` 公开声明；保留字段加 ABI 兼容说明注释/布局不变；opaque handle typedef guards；**公开 opaque `litenpu_context_t` typedef 已加入（`litenpu.h`，完整 context API/行为 Phase 5，shape 见 ADR-0007）**；`driver/backends/linux_backends_init.c` 将定义标记 `LITENPU_API`，`driver/include/internal/litenpu_linux.h` 作为内部声明并标注自动注册；`driver/common/litenpu_bo.c` 通过内部头引用（`LITENPU_LINK_LINUX_BACKENDS` 静态链接保留）；`test/c_fixtures/phase2_abi_check.c` 公共 ABI 布局快照已存在。
  - `driver/include/internal/litenpu_package.h`（package ABI schema/helpers 从 `litenpu_hw_regs.h` 拆出；`hw_regs.h` 保留兼容 include）、`driver/include/internal/litenpu_bo.h`（BO/device 契约从 `litenpu_driver.h` 拆出，driver header 作为兼容 umbrella）、`driver/include/internal/litenpu_profile.h`（默认 no-op profiling hooks/counters schema v1）、`driver/include/internal/litenpu_context.h`（opaque context handles、context roles、descriptor ownership/thread-safety enums 与所有权契约文档；零运行时/ABI 行为变更）。
  - `driver/include/internal/litenpu_backend.h`：新增 `LITENPU_BACKEND_OPS_ABI_VERSION = 1u`、`LITENPU_BACKEND_OPS_PTR_FIELDS = 12u`、`LITENPU_BACKEND_OPS_STRUCT_SIZE` 及固定 vtable 布局 static assert（完整 ops/registry/错误命名空间属 Phase 5 实现/硬化；Phase 2 已冻结契约）。
  - 上述变更均为并行实现 agent 正在工作的当前工作树内容；本次文档 agent 仅编辑 `doc/`、`docs/api_software.md`、`demo/riscv_linux/README.md` 与 `.gitignore`，未修改任何代码/测试；`doc/20261216_litenpu_software_refactor_execution_plan.md` 的冻结 §1.3 契约语义未改写，仅追加执行澄清与阶段任务/门禁措辞。
- **后续阶段尚未完成项（不得据文档视为已完成；Phase 2 契约交付/测试已全绿）**:
  - **Phase 2 出口必须交付（当前状态核对：已落盘并全绿）**: 公开 opaque `litenpu_context_t` typedef 已加入 `litenpu.h`（ADR-0007 冻结 API shape/线程安全矩阵；尚无公开 context 函数；完整 context API 声明/行为 Phase 5）；A-03 `spec/capability_geometry.json` + `tools/gen_contracts.py --check` + 生成常量头已落盘且 `--check` 通过，tamper 反向测试通过；`compiler/diagnostics.py` 派生 ratio 已不序列化且 `from_dict` 拒绝（测试守护回归）；`test/test_abi_compat.py`（10/10）与 `test/test_capability_matrix.py`（10/10）均存在并通过（combined 20/20），覆盖 public header C/C++/ABI 布局、`litenpu_context_t` typedef、`litenpu_linux_init` 移除/自动注册、符号导出、内部头组合、backend ops/profile、当前 v5/v4 package/corruption、A-03 `--check`/tamper、geometry/capabilities/diagnostics/spec/boundaries 与跨语言/RTL 只读对照。**Phase 2 保留当前 v5 baseline/ABI/corruption 测试**（不改 ABI）；确定性 package fixture **v6 schema/validator + v4/v5 干净拒绝负向 fixture（不保留 v4/v5 接受 fixture）** 与 Phase 3A layout algebra/plan schema/boundary lint 测试归 **Phase 3A**；实际 v6-only 切换归 **Phase 4**；Phase 2 契约测试已全绿，Phase 2 出口只剩验证/文档门禁。
  - `litenpu_backend_ops_t` 完整 ops 表（init/open/caps/alloc/free/import/export/map/unmap/sync_range/submit/wait/fence/poll/cancel/reset/stats/error）、独立错误命名空间、显式 link-time registry、移除 weak hooks/`getenv`/`g_static_*`/`preferred_core` 及运行时上下文/池/per-slot 行为（完整实现与并发/生命周期测试主要在 Phase 5；Phase 2 当前只有部分契约头/骨架与静态断言）。
  - `compiler/diagnostics.py` 尚未接入 lowering/packer/CLI/`--strict-hw` 或输出 schema 文件（文档声明契约 v1；集成属 Phase 4）；`geometry.py`/`capabilities.py` 尚未迁移 lowering 本地公式/谓词（属 Phase 4）；ABI v6 包格式实现（仅 v6、拒绝 v4/v5）与 v4/v5 接受路径移除属 Phase 4（Phase 3A 冻结契约/schema/校验规则、交付 clean-reject 负向测试与 R1；Phase 3B 仅 legacy 删除，不改 v4/v5 接受路径，见 E-02）。
  - kernel UAPI/窄 bus ops 行为硬化与拆分属 Phase 7（Phase 2 仅冻结契约）。
  - `software/pcie_boot_rom` vs `firmware/` 目录决策 ADR 未在本批 ADR 中给出（如需要搬迁，仍按单独 ADR 在 Phase 8 前待决；该目录为生产资产，不随 Phase 3B legacy 删除）。
  - 最终清理/安装导入/板级验收属 Phase 8（Phase 8 前不做板级测试，E-01）。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-ARCH` | public/internal 头拆分：`litenpu.h` 只保留稳定 API，移出/隔离 `litenpu_linux_init()`；新建/整理内部头 types/backend/package/session/runner/bo/cmd/scheduler/profile/context；只安装公开头；public header C/C++ 自包含编译测试（覆盖已落盘的公开 `litenpu_context_t` typedef；ADR-0007 冻结 API shape/线程安全矩阵，完整 API 声明/行为 Phase 5）；定义完整 `litenpu_backend_ops_t`（init/open/caps/alloc/free/import/export/map/unmap/sync_range/submit/wait/fence/poll/cancel/reset/stats/error）与显式 link-time registry/vtable 版本（**Phase 3 修订：仅为平台传输边界，无 model/op/layout 语义**）；定义 device/model/session/runner/context 上下文、所有权/生命周期/线程安全矩阵、descriptor 生命周期、allocator/pool 接口、session 并发语义〔增补 A-19：`slot` 对外定名为 `litenpu_context_t`，并冻结 context 间/内的并发规则、`LITENPU_ERR_BUSY`、线程安全矩阵与 `session` 的稳定糖定位；Phase 2 冻结 typedef/API shape，行为 Phase 5〕；定义 kernel UAPI/版本/校验信任边界/bus ops；定义 package/plan/diagnostics schema 与独立版本矩阵（**Phase 3 修订：package v6-only/no v4-v5 兼容；不冻结 legacy**；诊断派生 ratio 不序列化）；建立单一 capability/geometry spec（A-03：`spec/capability_geometry.json` + `tools/gen_contracts.py --check` + tamper 反向测试，覆盖 `common.py`/C headers/UAPI/`software/include` boot ROM 头/RTL 常量只读对照，**Phase 2 出口交付物；spec/generator/生成头已落盘，tamper 反向测试已加入 `test/test_abi_compat.py` 并通过**）；编写 ADR（含 ABI v6 方向、descriptor ownership、backend registry、目录决策、`doc/` 跟踪；Phase 3 ADR 0011/0012 修订/替代旧兼容条款） | 契约头/ADR/单一 spec 与测试；已交付 ADR 0005–0012、权威文档 Phase 2 更新、header split、公开 `litenpu_context_t` typedef、spec/generator/生成头、diagnostics 对齐、`test/test_abi_compat.py`（10/10 通过）与 `test/test_capability_matrix.py`（10/10 通过，combined 20/20 绿）；Phase 2 出口仅剩验证/文档门禁复核 |
| `IMP-RT` | 添加 context/backend/pool/profile 接口骨架并保持行为不变；把 `litenpu_session.c` 的 `getenv()` 和 `litenpu_bo.c` 的弱符号注册钩子列入迁移清单；预留 `litenpu_profile.h` no-op 接口 | 行为无变化的接口骨架 |
| `IMP-COMP` | 暴露 `geometry.py`、`capabilities.py`、`diagnostics.py` 契约 API/schema 初版；按 ADR-0010 对齐 `diagnostics.py`（派生 ratio 不再出现在 `to_dict`，`from_dict` 拒绝未知/派生 key——当前已对齐）；配合 A-03 spec 生成器（`spec/`/`tools/gen_contracts.py`，当前已落盘且 `--check` 通过）Phase 2 出口交付 | capability/diagnostics 契约与 single-source spec |
| `IMP-TEST` | **保持当前 v5 baseline/ABI/corruption 测试全绿**（Phase 2 不改 package ABI）；`test/test_abi_compat.py`（10/10 通过：public header C/C++ 自包含编译/ABI 布局（含 `litenpu_context_t` typedef）、`litenpu_linux_init` 移除/自动注册、符号导出、内部头组合、backend ops/profile、当前 v5/v4 package/corruption、A-03 `--check` + tamper 反向测试）与 `test/test_capability_matrix.py`（10/10 通过：geometry/capabilities/diagnostics/spec/boundaries、跨语言常量与 RTL 只读对照）均存在并通过（combined 20/20）；更新架构边界检查（含 `getenv`/弱符号/平台宏规则）；**v6 schema/validator + v4/v5 clean-reject 负向 fixture（无 v4/v5 接受 fixture）与 layout/plan schema/boundary lint 测试归 Phase 3A** | 契约测试套件（当前 v5 基线 + Phase 2 契约门禁，20/20 全绿） |
| `V-STATIC-P2` | 检查公开 API 未泄漏内部结构/平台细节；ops/context 语义完整且无隐藏全局可变状态设计；ABI/capability 谓词一致；kernel 信任边界/UAPI 规则完整；无绝对路径；无 RTL 修改；ADR 覆盖 1.3 全部契约项（含 Phase 3 硬切换/无兼容修订，不冻结 legacy/v4-v5 兼容）；**Phase 2 出口检查**：ADR 0005–0012 存在、公开 `litenpu_context_t` typedef 已声明且 ADR-0007 API shape/线程安全矩阵冻结、A-03 `tools/gen_contracts.py --check` + tamper test 通过、diagnostics ratio 对齐、docs 门禁通过 | 静态验收报告 |
| `V-SIM-P2` | 独立编译 public header（C/C++ 严格告警）、ABI/capability/契约测试、A-03 生成物 `--check`/tamper 反向测试、骨架构建、现有 v5 baseline/ABI/corruption 测试与快速 0-ULP 回归确认行为未变（契约骨架阶段）；审查 skip | 仿真验收报告 |

**出口条件**: 1.3 全部契约有书面 ADR 与测试（含 Phase 3 硬切换/单版本 v6-only/tensor-layout-ExecutionPlan 契约修订）；public API 稳定；**Phase 2 出口交付（当前已落盘项须验证）**：公开 opaque `litenpu_context_t` typedef（已加入 `litenpu.h`）+ ADR-0007 完整 API shape/thread-safety matrix（完整行为 Phase 5）并通过 public header 自包含编译/ABI 测试；A-03 `spec/capability_geometry.json` + `tools/gen_contracts.py --check`（已通过）+ tamper 反向测试（`test/test_abi_compat.py::test_09` 与 `test/test_capability_matrix.py::test_06` 通过；`test_abi_compat.py` 10/10 + `test_capability_matrix.py` 10/10，combined 20/20 全绿）通过；`compiler/diagnostics.py` 派生 ratio 不序列化/`from_dict` 拒绝（已对齐，测试守护回归）；**保留当前 v5 baseline/ABI/corruption 测试且全绿**（历史当前树基线，〔E-09 clean-build〕不构成旧版本兼容承诺；v6 schema/validator + v4/v5 clean-reject 负向测试在 Phase 3A，实际 v6-only 切换与 v4/v5 接受路径/旧 reader/fallback 移除在 Phase 4）；compiler/runtime 对同一模型给出相同 capability/plan 判定〔增补 A-09 移交：partitioner 一致性判定移至 Phase 6 出口，见下〕；不冻结 legacy/v4-v5 兼容；除契约骨架/公开 typedef 外行为不变；**B1 文档门禁通过（E-05：文档已恢复、ADR 0005–0012 存在、已跟踪权威文档无 `D` 状态）**。

- **〔增补 A-09 移交〕**: 原"compiler/runtime/partitioner 对同一模型给出相同 capability/plan 判定"在本阶段**不可能成立**——partitioner（`adapters/` 下的 ORT `ep_partitioner.py` 与 ET `aot_partitioner.py`）的公共规则归一化在 Phase 6。Phase 2 出口改为只要求 **compiler 与 runtime 同判**（capability/geometry 单一真源，A-03 生成物一致、`gen_contracts --check` 绿）；partitioner 同判的判定**显式移至 Phase 6 出口条件**。
- **〔增补 A-01 门禁〕**: 增加 §0.2 的 B1 检查（ADR `0005`–`0012` 落盘 + `doc/` 已跟踪文档无 `D` 状态），未通过不得 PASS。**状态（E-05）**: 已解除（文档已逐项恢复、ADR 0005–0012 已落盘）；Phase 2 出口仍检查该门禁。
- **〔增补 A-19〕**: 并发句柄语义已冻结为「`litenpu_context_t` = execution context，context 间并发安全 / context 内 in-order / 同 context 并发返回 `LITENPU_ERR_BUSY`」，ADR-0007 含逐项线程安全矩阵与对应测试名，public header 的自包含编译测试覆盖新句柄（Phase 2 冻结 typedef/API shape，完整行为与 `test_context_concurrency.py` 在 Phase 5）；`session` 的"稳定糖"定位已书面记录。未冻结命名与仲裁规则不得 PASS。
- **〔增补 A-03/E-03〕**: Phase 2 出口必须交付 `spec/` 单一真源 + `tools/gen_contracts.py --check` 退出码 0 + 篡改生成物后失败的反向测试。**当前状态**：`spec/capability_geometry.json`、`tools/gen_contracts.py` 与生成常量头已落盘，`--check` 通过；tamper 反向测试已加入 `test/test_abi_compat.py`（test_09）与 `test/test_capability_matrix.py`（test_06）并通过（10/10 + 10/10 = 20/20 全绿）；`compiler/geometry.py`/`capabilities.py` 只查询/校验，不持有第二份字面量真源。
- **〔增补 A-20/A-21/A-22〕**: §1.3 第 8/12/14 条新增的三组契约必须书面冻结且互相自洽——(a) `lp_step_t` 的 `engine_id`/`waits_on` 语义与 validator 规则（无环、仅前序引用）；(b) plan 为 tile 级 + `hw_geometry` 指纹字段表；(c) `source_op_index`/name 引用、`lp_step_kind_t` 闭合声明、model load 内存准入错误码。全部写入 ADR-0008/0010/0011 修订并经 `V-STATIC-P2` 交叉检查（三者不得互相矛盾）。

---

### Phase 3 — Tensor/Layout 契约、ExecutionPlan 与 Legacy 硬切换（预计 1–2 周）〔增补 A-10 修订：本阶段拆分为 **3A（本节的加法部分）** 与 **3B（新增的删除阶段，见本节末）**〕

**目标**: 冻结 canonical tensor/layout 契约、不可变 `ExecutionPlan`、纯 layout primitives 与单版本 package ABI v6 方向；并在本阶段硬删除全部 legacy 栈/旧包兼容/旧 URI 别名（ADR-0011/0012；**〔E-09 clean-build〕无任何旧 bitstream/旧 package/旧编码兼容义务，旧版本/未知版本确定性拒绝**），为 Phase 4 compiler 与 Phase 5 runtime 解耦。本阶段只交付契约/头/模块 skeleton、校验测试、边界 lint 与硬删除；完整 compiler/runtime 行为仍在 Phase 4/5，且**不改 RTL**。

> **〔增补 A-10〕Phase 3 拆分为 3A / 3B（修正顺序缺陷）**
>
> **评审问题**: 原计划在本阶段一次性删除 `software/src`、LXSL 全栈、`c_sw`/`migen_sim`/`xsim`/`fpga` 四个 harness tier 与 v4/v5 接受路径，而替代物（plan validator/executor、mock/host runtime）是 Phase 4/5 才建，Phase 3 自己的交付物只是"skeleton / 无行为变更"。这产生两处硬矛盾：
>
> 1. `V-SIM-P3` 要求跑"迁移后的快速 0-ULP smoke"，但迁移目标在 Phase 3 尚不存在（原文档自相矛盾）。
> 2. Phase 3 出口到 Phase 8（`V-HW-FINAL`）之间没有任何板级验证路径，最长约 3–4 个月无硬件证据；且"每阶段可独立回滚"对已删掉验证路径的阶段不成立。
>
> **拆分方案**:
>
> - **Phase 3A（加法，可独立回滚）**: 承载原 Phase 3 的全部"契约 / spec / 头 / skeleton / property test / boundary lint / ADR / 文档"交付物，外加 **R1 最小垂直切片**。**不删除任何现有路径**，旧 oracle 与旧 tier 继续可用。出口条件 = 原 Phase 3 出口条件去掉"无 legacy 引用 / 无 v4-v5 支持"两项（移交 3B）。
> - **Phase 3B（删除，受门禁）**: 新增独立阶段（见下节），承载原 Phase 3 的全部删除动作（含 `software/src` 移除）。**Phase 4/5 中"已删除"的引用保持不变**（删除仍在 Phase 4 之前完成），只是删除本身要求先有跑得通的替代物。
> - **R1（Phase 3A 必须交付的最小垂直切片）**: 用**一个** GEMM 模型跑通 编译（`layout_normalize` + plan builder）→ v6-only package → plan validator → mock/host runtime 执行 → 与 numpy emulator 0-ULP 全等，命令见 §5.8。R1 的作用是让契约先被**一次真实执行**验证过、再据此冻结大范围契约，规避"13 条契约 / 10 个 ADR 先冻结、写代码时返工"的风险——本文档在 24 小时内即因 ADR-0011/0012 重写 Phase 1/2 结论，已是该风险的实证。
> - **R2（Phase 3B 前置，〔执行澄清 E-01 修订〕现为 R2-SIM）**: 原定义为生产路径板级 smoke（真实板卡经 `baremetal://`/`npu://` 0-ULP）已由 2026-12-16C 决定取代——**Phase 8 前不做任何板级测试**；R2-SIM = 仿真/主机生产路径 smoke：R1 最小垂直切片 + fast sim/host 新 plan/runtime 生产路径 0-ULP（不链接 `software/src`、不依赖 LXSL/板卡，对照 numpy oracle / golden 语料）。原"无板卡阻止 3B"条款改为"R2-SIM 未通过则保留旧路径可用，不得删除"；板级 `V-HW-FINAL` 仅在 Phase 8 执行，无板卡记为 `BLOCKED` 且不得以旧 LXSL 流程替代 PASS。原 R2 板级定义保留于此仅作历史记录，不再作为 Phase 8 前任何阶段的门禁。

**设计/切换要点**:
- **Canonical tensor/layout 契约**: `lp_tensor_desc_t` 携带 addr、dims、byte/element strides、row_stride_bytes、offset、valid_m/n/k tails、dtype、layout_kind、quant_desc、flags 与显式 memory spans；有限闭合 `lp_layout_kind_t`（`RAW`/`PADDED_ROW`/`TILED_BLOCKED`/`ONCHIP`）；`lp_quant_desc_t`；禁止 runtime 组合式分散解释 `STRIDED_*`/`PAD64_*`/`TILE_BLOCKED_*`/IO layout/prepack flags（ADR-0011）。
- **不可变 compiler-emitted `ExecutionPlan`**: `tensors[]`、有序 `steps[]`、显式 layout transforms、memory/arena/BO/lifetime plan 与 diagnostics；闭合 `lp_step_kind_t`（`COMPUTE_HW`、`COMPUTE_CPU`、`COPY_STRIDED`、`PAD_TAIL`、`TRANSPOSE`、`COMPACT_ROWS`、`QUANTIZE`/`DEQUANTIZE`、`SYNC_RANGE` 等）。compiler `layout_normalize` pass + plan builder 冻结全部 layout/stride/tail/padding/prepack/quant 决策；runtime 只加载/校验/执行 plan，不推导 geometry/layout。
- **〔增补 A-17〕重定位契约（address-free descriptor 模板 + `lp_reloc_t`）**: compiler 发射地址无关的 `HWTileDesc` 模板与重定位表，runtime 仅在 load 期解析、submit 期 patch 地址，不做任何语义 lowering（详见 §1.3 第 14 条）。Phase 3A 冻结 `litenpu_reloc.h`/plan schema 字段、`bo_slot` 索引语义、越界/重复/缺失校验规则与错误码，并交付 `test_reloc_contract.py` 骨架；**`cmd/descriptor emitter` 的归属从 runtime 改判为 compiler**（Phase 4 `IMP-COMP`），Phase 5 `IMP-RT` 只保留 reloc 应用器。
- **〔增补 A-18〕package 基数契约**: 冻结"v6 package 恰含 1 个 `ExecutionPlan`"、`LITENPU_ERR_PLAN_COUNT` 错误码、`PLAN_DIRECTORY` 预留 section id 号段（不实现），并交付 `test_plan_cardinality.py`（0 个 / 2 个 / 损坏 directory 全部干净拒绝）。该契约决定 section directory 的形状，**必须在 3A 定死**，不得延后。
- **〔增补 A-20；E-07/ADR-0013 修订〕step 并发与静止部分序**: 冻结 `engine_id` 闭合枚举、`waits_on[]` 语义（数组顺序 = 提交顺序；只允许引用前序；无环；缺失即 `LITENPU_ERR_BAD_PLAN`）、以及"runtime 不得隐式合并/动态调度"的纪律（§2 约束 14 按 E-07 解释）。Phase 3A 交付 `test_plan_schedule.py` 骨架（mock/静态顺序等价 + 非法依赖拒绝 + 冲突闭包负向；**不宣称硬件并行/重叠**）；`engine_id` 仅为资源分类，不映射硬件队列；`waits_on` 不编码硬件等待位/屏障；冻结 ABI v3 执行器按数组顺序提交到单核 in-order ring。
- **〔增补 A-21〕tile 级产物 + HW 几何指纹**: 冻结"`ExecutionPlan` 为 tile 级、runtime 不计算 tile 数/tail/stride"与 `hw_geometry` 字段表 + hash 算法 + 逐字段比对规则；交付 `test_hw_geometry_fingerprint.py` 负向 fixture（同 `feature_mask`、不同 `TILE_M`/`SIMD_K` 必须拒绝）。
- **〔增补 A-22〕可定位性与枚举闭包**: 冻结 `source_op_index`/`NAMES` section 引用、`lp_step_kind_t` 的**闭合**声明（"等"字删除）、未知 step kind 拒绝路径，以及 model load 内存准入的错误码与诊断字段。
- **〔增补 A-23〕冲突驱动的依赖闭包**: 冻结 `lp_step_t.access[]` 的字段与 `buffer_slot ↔ bo_slot` 同空间规则、`waits_on` 由区间冲突推导（RAW/WAR/WAW）的算法口径、validator 冲突闭包复核规则与错误诊断（必须报出 `buffer_slot` + 区间），以及"`engine_id` 仅表示资源互斥"的收窄语义。交付 `test_plan_schedule.py` 的冲突负向用例与"拒绝 ⟺ 真实冒险"属性测试。
- **〔增补 A-24〕tile 流水契约**: 冻结 `tile_loop{tile_count, pipe_depth, stages[]{engine_id, lag, access[]}}` 的 schema 与执行语义（声明式、不展开、runtime 机械轮转）、`pipe_depth` 与 workspace 份数的相容性规则、以及"runtime 不得调整深度/重排 stage"（§2 约束 15）。交付 `test_tile_pipeline.py` 骨架（`pipe_depth ∈ {0,1,2}` 逐位相等 + 不相容拒绝）。**〔E-07 修订〕** 冻结 HW ABI v3 不支持跨 tile 流水：`pipe_depth>0` 仅保留 schema/模拟器契约与负向测试，ABI v3 编译/加载/执行路径必须 capability-gated 确定性拒绝（错误码按修订 ADR-0011/0013）；active `COMPUTE_HW` `tile_loop` 必须至少包含一个 `TILE` `lag=0` stage（tile `i` 映射 template/descriptor `i`），零 stage 或无 `TILE` `lag=0` 由 schema/validator 在 ABI v3 `pipe_depth>0` 能力门禁前确定性拒绝为 `LITENPU_ERR_BAD_PLAN`；mockplan stage 旋转/重复 TILE stage/非 TILE no-op 仅允许作为显式标注的 simulator-only schema/ordering 契约测试（`mock_only=True`、`hardware_overlap_measured=False`），不是合法硬件执行语义、不作硬件重叠/流水证据；Phase 4/5 不再要求真实模型 `pipe_depth>=2`。
- **〔E-07 修订〕Phase 3A 模板/能力门禁/模拟语义纠偏（2026-12-16 审计接受）**: (a) `TEMPLATES` 冻结格式必须是真实 64B `HWTileDesc`（`16×u32`，32-bit 偏移 + `AddrSpaceID`/`BASE_REG`/`OP_SET_BASE` 绑定，见 `driver/include/internal/litenpu_hw_regs.h`/`common.py`）与 `lp_reloc_t` 对齐；早期 Phase 3A 中间工作树的 `LPT1`（`<8I4Q` 64-bit 绝对指针）已由当前 Phase 3A 工作树的真实 64B `HWTileDesc` 模板 + width32 reloc 替换（无 LPT1 硬件模板），但作为规则 `LPT1` **不得**作为硬件模板冻结；(b) `engine_id` 仅资源分类、`waits_on`/`access[]` 仅静态安全/顺序校验，不映射硬件队列/等待位/屏障，派发骨架返回恒等序只代表确定性顺序提交；(c) `tile_loop` 校验补齐 stage 间同 tile/跨 lag 冲突、engine 互斥、copy 映射/template 对应关系以及 `tile_count`/template 总数一致性，并要求 active `COMPUTE_HW` loop 至少含一个 `TILE` `lag=0` stage（零 stage/无 `TILE` `lag=0` 在 ABI v3 `pipe_depth>0` 能力门禁前拒绝为 `LITENPU_ERR_BAD_PLAN` schema-first），再加 ABI v3 `pipe_depth>0` 能力门禁/负向拒绝；(d) R1 允许串行 `mockplan`（`engine_id=TILE`、`pipe_depth=0`），但不得以 mockplan `waves`/`force_serial`/非 TILE no-op/多 TILE 幂等重放宣称硬件并发或重叠；这些非 TILE/重复 TILE 行为仅允许作为显式标注的 simulator-only schema/ordering 契约测试（`mock_only=True`、`hardware_overlap_measured=False`），不是合法硬件执行语义；(e) 真实 `HWTileDesc` 字节模板 + C mock backend/CommandRing 0-ULP 在 Phase 4 起为硬门禁（Phase 3A 允许先以 Python mockplan 验证串行契约，但模板格式须先对齐真实 HWTileDesc；若 3A 出口未替换 LPT1，必须在出口记录为已知过渡项且 Phase 4 前替换）；(f) 当前 Phase 3A 工作树中 E-07 修正、新测试/lint 与文档已落盘并通过独立验证（真实 64B `HWTileDesc`/width32 reloc 模板替换 LPT1、`pipe_depth>0` 默认 `LITENPU_ERR_UNSUPPORTED_OP` 能力门禁、`tile_loop` 冲突/copy/模板与总 `template_count` 校验、移除 mockplan `waves` 假重叠宣称；新 lint 规则已加入且 baseline 未变；`V-STATIC-P3A` PASS 零剩余缺陷 `build/refactor/verify/P3A/static/report_r3.md`；`V-SIM-P3A` 复验 PASS 161 tests/0 skips、R1/R2-SIM fresh 0-ULP 2 samples/24 bytes `build/refactor/verify/P3A/sim/report_r2.md`），Phase 3A 已完成并随本 Phase 3A 提交纳入跟踪。
- **纯 layout primitives 模块**（`driver/common/layout/` 或等价内部模块，`IMP-RT`/`IMP-COMP` 共同契约）: typed、deterministic、side-effect-free API（`copy_strided`、`pad_tail`、`transpose`、`compact_rows`、`quantize`/`dequantize`、`im2col`/`pad`）；由 CPU fallback、host/mock runtime、compiler/emulator parity tests 共享；operator math 与 layout handling 分离；cmd/descriptor emitter 将 plan lower 到 `HWTileDesc`；`session_io` 为唯一 user tensor↔canonical descriptor 边界。
- **禁止动态 hook/callback** 用于 layout/stride/padding/tail/quant/operator dispatch；允许闭合 enum/static const table 编译期分发。仅保留现有版本化 `litenpu_backend_ops_t` 作为平台传输边界（open/caps/alloc/sync/submit/wait/irq/close 等；无 model/op/layout 语义）。
- **单版本 package ABI v6 only**: versioned section directory/TLV 承载 ExecutionPlan/tensor layout/quant/reloc section + constant/NAMES section，CRC/bounds/overlap/hash/alignment 校验按修订后的 ADR-0010/0011；完全放弃 v4/v5 兼容与旧包 fallback；v4/v5 旧包在解析前干净拒绝（如 `LITENPU_ERR_BAD_ABI`）；只保留拒绝负向测试，不保留 v4/v5 接受 fixture。**〔执行澄清 E-02/E-04：实施分界〕**：Phase 3A 冻结 v6 schema/validator + 交付 v4/v5 clean-reject 负向测试；Phase 3B 仅执行下条 legacy 硬删除，**不**删除当前 v4/v5 loader/emulator 接受路径；Phase 4 随完整 v6-only compiler+loader 实现实际切换并移除 v4/v5 接受路径，出口要求 v4/v5/未知版本端到端 clean-reject 负向测试；目标仍为 Phase 8 前达成 v6-only。
- **Legacy 硬删除（无 backward compatibility）**: Phase 3B 删除 `firmware/legacy_lxsl/`、`deploy/legacy_lxsl.py`、`LXSLClient`/framed serial scheduler parser/transport、legacy job scheduler ABI v2、LXSL deploy/bundle/bench/harness FPGA 路径；删除 `software/src/`、`software/__init__.py` deprecated helpers（若文件仅剩 legacy helper 导出则删除该文件/包；`setup.py` 不再打包 `litenpu.software` 的 `src/*`、legacy headers 或 legacy helper，仅保留生产 boot ROM 资源）、`software/include/litenpu_runtime.h`/`litenpu_scheduler.h`；保留 production `software/pcie_boot_rom/` 与所需 `software/include/litenpu_abi.h`/`litenpu_hal.h`。依赖旧 runtime/LXSL 的 `c_sw`/`migen_sim`/`xsim`/`fpga` LXSL tier 迁移到新 plan/runtime/mock/emulator 或移除；无 `--legacy-lxsl`、无过渡 LXSL 硬件路径/兼容 shim；最终硬件验证只用生产 `npu://`/`baremetal://` 路径。legacy URI 别名 `npu_dev://`、`soc://`、`litex://` 删除，仅 canonical `npu://`（canonical index/BDF 形式）、`baremetal://`、test-only opt-in `mock://`；已删除的 UIO/PCIe 后端保持删除。旧 job scheduler ABI v2 随 legacy 删除；旧 package ABI v4/v5 完全放弃（不保留接受/fallback fixture，仅保留 clean-reject 负向测试），但接受路径的实际移除与 v6-only parser/emitter 切换在 Phase 4（E-02）。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-ARCH` | 验证/冻结 ADR-0011/0012（已在 Phase 2 文档收口落盘；**〔E-07〕并按另一 ADR owner 修订后的 ADR-0011/0013 对齐：`engine_id` 仅资源分类、`waits_on`/`access[]` 静态安全、ABI v3 `pipe_depth>0` capability-gated 拒绝、`overlap` 改为静态潜在指标/诊断**），修订 ADR-0003/0004/0010〔增补 A-17/A-18/A-19：同时核对 ADR-0007（`litenpu_context_t` 并发与线程安全矩阵）与 ADR-0010（plan 基数 + `LITENPU_ERR_PLAN_COUNT` + `PLAN_DIRECTORY` 预留）、ADR-0011（reloc 契约与 emitter 归属）〕〔增补 A-20/A-21/A-22：另冻结 `engine_id` 闭合枚举与 `waits_on[]` 静态部分序语义、tile 级 plan 与 `hw_geometry` 指纹字段表与 hash、`source_op_index`/`NAMES` 引用、step kind 闭包与未知 kind 拒绝路径、model load 内存准入错误码〕〔增补 A-23/A-24；E-07：另冻结 `access[]` 区间语义与 `buffer_slot ↔ bo_slot` 同空间规则、冲突闭包复核算法与诊断格式、`tile_loop`/`pipe_depth`/`stages[].lag` schema 与 ABI v3 能力门禁/负向语义，不作未支持硬件流水执行承诺〕；冻结 `lp_tensor_desc_t`/`lp_layout_kind_t`/`lp_quant_desc_t`/memory span/`lp_step_kind_t`/ExecutionPlan schema 与校验规则；冻结 **`lp_reloc_t` 与真实 64B `HWTileDesc`（16×u32 + `AddrSpaceID`/`BASE_REG`/`OP_SET_BASE` 对齐）address-free descriptor 模板 schema**，拒绝把自定义 LPT1 作为硬件模板；冻结 v6-only section directory/TLV（ExecutionPlan/tensor layout/quant/reloc + constant/NAMES section）与 v4/v5 clean reject 规则（实施分界 E-02：3A 仅 schema/validator + clean-reject 负向测试，接受路径移除+v6-only 切换在 Phase 4）；更新 ARCHITECTURE/COMPATIBILITY/PRODUCTION_INVENTORY/执行计划与文档清单 | ADR/headers/plan/ABI/reloc spec 与权威文档 |
| `IMP-RT` | 添加内部 tensor/plan/layout 契约头 skeleton（canonical descriptor/plan/layout-kind/step-kind/quant/spans）〔增补 A-17：另加 `litenpu_reloc.h` 与 load 期 reloc 解析/校验 skeleton；明确 runtime 侧**只**做地址 patch，不含语义 lowering〕〔增补 A-20/A-21/A-22；E-07 修订：另加静态依赖/顺序提交 API skeleton（`engine_id` 仅资源分类，`waits_on` 静态校验/数组序提交；不编码硬件队列/屏障/等待位）、`hw_geometry` 逐字段校验 skeleton、未知 step kind 拒绝路径；runtime 侧**不出现**任何 tile 数/tail/stride 计算〕〔增补 A-23/A-24；E-07 修订：另加 load 期冲突闭包复核与 ABI v3 `pipe_depth>0` 能力门禁/确定性拒绝 skeleton；不实现未支持的硬件 tile 流水轮转；明确 runtime **不**决定深度、**不**重排 stage、**不**补插等待〕；定义 pure layout primitives API skeleton 与 C 侧测试（无全局状态/无 OS/backend 依赖/无动态 hook）；无行为变更（完整 executor/layout ops 在 Phase 5） | 内部头/primitive/reloc API skeleton 与 C 测试 |
| `IMP-COMP` | 定义 compiler 侧契约表面/spec：`layout_normalize` pass 与 plan builder 的输入输出、canonical descriptor 构造/校验、ExecutionPlan 发射与诊断接口、v6-only package 发射契约（不实现完整 lowering 行为，Phase 4 完成）〔增补 A-17/A-18：并定义 **真实 64B `HWTileDesc` 模板（16×u32/偏移+space reloc，非 LPT1）+ reloc 表发射契约**（地址无关产物）与 **单 plan 发射契约**（basename/plan 数/`PLAN_DIRECTORY` 预留）〕〔增补 A-20/A-21/A-22；E-07 修订：并定义 **tile 级发射契约**（每 tile 的模板/reloc 区间归属）、step 的 `engine_id`（执行资源分类）与 `waits_on`（静态依赖/顺序）生成规则（不生成不受支持的硬件并发/双缓冲/预取）、`source_op_index`/`NAMES` 发射、`hw_geometry` 指纹写入规则〕〔增补 A-23/A-24；E-07 修订：并定义 **arena 区间冲突分析（RAW/WAR/WAW）→ `waits_on` 推导**的实现契约、`tile_loop` 的 `pipe_depth=0` 默认/ABI v3 不支持 `pipe_depth>0` 的编译/诊断规则与 workspace 份数 schema 校验；不要求生成真实硬件跨 tile 流水〕 | compiler contract surface/spec |
| `IMP-BUILD`〔增补 A-10/A-11 移交 → Phase 3B〕 | 硬删除全部 legacy 路径/头/helpers/别名与打包引用（含 `deploy/legacy_lxsl.py`、`firmware/legacy_lxsl/`、`software/src/`、legacy headers、LXSL 路径、旧 URI 别名的代码/构建/打包/帮助/测试文档引用）；保留 `software/pcie_boot_rom/` 与 `litenpu_abi.h`/`litenpu_hal.h`；更新 `setup.py`/source manifest/Makefile/install 规则，确保不打包 legacy；清理 legacy baseline 例外与过时工具文档（**本行任务在 Phase 3A 不执行，随 3B 门禁推进**） | 硬删除/构建/打包/文档清理 |
| `IMP-TEST` | layout algebra Python/C/emulator parity property tests；plan schema/validation tests；**v6 schema/validator 正向 fixture + v4/v5 clean-reject 负向 fixture（无 v4/v5 接受 fixture；Phase 4 升级为端到端并移除接受路径）**；边界 lint 增强（禁止 layout/stride/tail 逻辑出现在批准模块之外、禁止动态 hook/callback、禁止 legacy 引用/旧别名、无 `software/src` 编译）；结构/legacy gate 测试〔增补 A-17/A-18/A-19：另加 `test_reloc_contract.py`（地址无关性/逐字节一致（与真实 `litenpu_hw_tile_desc_t` 参考一致）/负向拒绝）、`test_plan_cardinality.py`（0 个与 2 个 plan 干净拒绝）、public header 新句柄自包含编译测试（Phase 2 出口已要求声明）〕〔增补 A-20/A-21/A-22；E-07：另加 `test_plan_schedule.py`（mock/静态顺序等价、非法 `waits_on` 拒绝、允许重叠 step 在 ABI v3 仍按序提交）、`test_hw_geometry_fingerprint.py`（同 feature_mask 不同 TILE_M/SIMD_K 拒绝）、step-kind **覆盖率矩阵**测试（model_matrix 全算子可表达为既有 step）〕〔增补 A-23/A-24；E-07：另加 `test_tile_pipeline.py`（schema/冲突/copy/TILE `lag=0` 要求负向 + `pipe_depth>0` ABI v3 拒绝；active `COMPUTE_HW` loop 零 stage/无 `TILE` `lag=0` 拒绝为 `LITENPU_ERR_BAD_PLAN` schema-first；`pipe_depth∈{0,1,2}` 数值相等及非 TILE/重复 TILE 行为仅显式标为 mockplan-only simulator schema/ordering 契约测试，`mock_only=True`/`hardware_overlap_measured=False`，不是合法硬件执行语义、不作硬件流水证据）、冲突闭包属性测试（拒绝 ⟺ 真实冒险）、"清空 `waits_on` 必须被拒绝"的反向证明；R1 串行 mockplan 允许；真实 HWTileDesc C mock backend/CommandRing 0-ULP 在 Phase 4 起为硬门禁（3A 记录待替换的 LPT1 过渡项如有） | 属性/契约/负向测试与边界 lint |
| `V-STATIC-P3A`〔增补 A-10：原 `V-STATIC-P3`，对应拆分后的 3A〕 | 检查 ADR-0011/0012/0013 与执行计划契约完整（含 E-07 修订）；确认 v4/v5 **clean-reject 负向测试**存在且非空壳〔增补 A-10：接受路径删除与"全仓无 legacy 引用"检查移交 3B〕；确认 layout/stride/tail 边界 lint 与无动态 hook 规则有效；`gen_contracts --check` 绿（A-03）、oracle 独立性检查绿（A-05）；**〔E-07〕确认未把 LPT1 当最终硬件模板（若暂留必须有明确过渡标记与 Phase 4 前替换项）、`engine_id`/`waits_on` 未伪称队列/等待位、`tile_loop` 能力门禁/冲突/copy 校验有效、mockplan `waves`/多 TILE stage 无假重叠宣称、当前 Phase 3A 工作树已修正并通过独立 `V-STATIC-P3A` 验证（PASS、零剩余缺陷）**；无绝对路径；无 RTL 修改；`software/pcie_boot_rom` 保留；R1 垂直切片证据可复现 | 静态验收报告 |
| `V-SIM-P3A`〔增补 A-10：原 `V-SIM-P3`〕 | 运行布局代数/parity 属性测试、plan 校验/旧版本拒绝测试、contract skeleton 构建、边界 lint/结构门禁、**R1 最小垂直切片串行 `mockplan` 0-ULP（§5.8，允许无板卡/无硬件重叠宣称）**、plan 预算（A-06）与既有 `c_sw` 快速 0-ULP（3A 阶段旧路径仍可用，作为并行对照）；审查 skip；禁止慢速大图 `migen.sim` | 仿真验收报告 |

**出口条件（〔增补 A-10〕以下为 Phase 3A 出口条件；删除类条件移入 Phase 3B）**:
- ADR-0011/0012 生效且文档/契约一致（〔E-07〕含修订后的 ADR-0011/0013 语义：ABI v3 单核顺序执行、`engine_id` 资源分类、`waits_on`/`access[]` 静态安全、`pipe_depth>0` capability-gated 拒绝、`overlap` 仅静态潜在诊断）；canonical tensor/layout/quant/ExecutionPlan/v6-only ABI spec 与头/skeleton 就绪；pure layout primitives API/skeleton 与 property tests 通过；plan schema/validation 与 v6 schema/validator + **v4/v5 clean rejection 负向测试**通过（不保留 v4/v5 接受 fixture；E-02/E-04）；边界 lint 新规则生效；`gen_contracts --check` 绿（A-03，Phase 2 出口交付物持续保持绿）。
- **〔增补 A-10；E-07 修订〕R1 最小垂直切片 0-ULP 通过**：编译 → v6 plan → mock/host runtime 执行 → 对照 numpy oracle 全等，且该链路**不链接 `software/src`**、不复用 runtime 的 layout primitives（A-05）；允许串行 `mockplan`（`engine_id=TILE`、`pipe_depth=0`），不得宣称硬件并发/重叠；**R1 的 `TEMPLATES` 必须对齐真实 64B `HWTileDesc`（16×u32 偏移 + `AddrSpaceID`/`BASE_REG`/`OP_SET_BASE` 绑定；LPT1 不得作为最终硬件模板；若暂留则明确列入 Phase 4 前必须替换的过渡项）**；真实 HWTileDesc C mock backend/CommandRing 0-ULP 在 Phase 4 门禁强制（3A 可先由 Python mockplan 验证串行契约）。
- **〔增补 A-17/A-18；E-07 修订〕契约就绪**：`lp_reloc_t` 与真实 64B `HWTileDesc` address-free descriptor 模板 schema 已冻结且 `test_reloc_contract.py` 骨架可运行（地址无关性、与 `litenpu_hw_tile_desc_t` 参考逐字节一致、越界/重复/缺失拒绝）；`test_plan_cardinality.py` 覆盖 0 个/2 个/损坏 directory 的干净拒绝与 `LITENPU_ERR_PLAN_COUNT`。
- **〔增补 A-20/A-21/A-22；E-07 修订〕契约与骨架就绪**: `test_plan_schedule.py` 骨架可运行（mock/静态顺序等价、非法 `waits_on` 拒绝、允许重叠 step 在 ABI v3 仍按序提交；`waves`/`force_serial` 仅是顺序模拟）；`test_hw_geometry_fingerprint.py` 负向 fixture 通过；step-kind 覆盖率矩阵测试已建立且**当前全部通过**（任何"新增 step kind 才能表达某算子"的情况必须在此暴露，不得留到 P4）；`source_op_index`/`NAMES` schema 与 tile 级 plan 的 section 归属已书面冻结。
- **〔增补 A-23/A-24；E-07 修订〕**: `lp_step_t.access[]` 与 `tile_loop` schema 冻结（`engine_id` 仅资源分类；`tile_loop` 补齐 stage 间冲突/copy/template 校验并要求 active `COMPUTE_HW` loop 至少含一个 `TILE` `lag=0` stage，零 stage/无 `TILE` `lag=0` 为 `LITENPU_ERR_BAD_PLAN` schema-first；ABI v3 下 `pipe_depth>0` 编译/加载确定性拒绝/能力门禁）；`test_plan_schedule.py` 的冲突负向用例与"拒绝 ⟺ 真实冒险"属性测试通过；`test_tile_pipeline.py` 骨架可运行（schema/负向/`pipe_depth>0` 拒绝 + active `COMPUTE_HW` loop 要求 `TILE` `lag=0` stage、零 stage/无 `TILE` `lag=0` 拒绝为 `LITENPU_ERR_BAD_PLAN` schema-first + `pipe_depth ∈ {0,1,2}` mockplan-only 模拟、深度/份数不相容拒绝）；`waits_on` 被清空后 validator 在至少一个真实模型上**必须拒绝**（证明依赖是推导而非写死串行）。
- **〔E-07 Phase 3A 状态（已独立验证）〕**: E-07 修正、新测试/lint 与文档已落盘并完成独立验证（真实 64B `HWTileDesc` 模板/width32 reloc 无 LPT1 硬件模板；`pipe_depth>0` 默认 `UNSUPPORTED_OP` 能力门禁、`tile_loop` 冲突/copy/模板与总 `template_count` 校验、32/64-bit reloc 校验；`tools/check_layers.py` 新 lint 规则、baseline 未变且 `findings=224 baselined=224 non_baselined=0`；`gen_contracts --check` PASS；`git diff --check` clean；无 RTL 修改；无 legacy 提前删除）。`V-STATIC-P3A` PASS（零剩余缺陷，`build/refactor/verify/P3A/static/report_r3.md`）；`V-SIM-P3A` 复验 PASS（`build/refactor/verify/P3A/sim/report_r2.md`：selected suite 161 tests OK / 0 skips；R1/R2-SIM fresh 0-ULP PASS，2 samples/24 bytes、0 skips，plan_bytes 5312、templates 3/192B、relocs 12、tiles 3、pipe_depth 0、mock-only labels；plan budget PASS；driver prod/mock builds 与 strict C99 compiles PASS）。Phase 3A 实现/测试/lint/文档已完成并随本 Phase 3A 提交纳入跟踪。
- **〔增补 A-10 移交 → Phase 3B〕无 legacy 引用**：`firmware/legacy_lxsl/`、`deploy/legacy_lxsl.py`、`LXSLClient`/串行 scheduler parser/transport、legacy job scheduler ABI v2、`software/src/`、`software/__init__.py` legacy helpers、`software/include/litenpu_runtime.h`/`litenpu_scheduler.h`、legacy URI 别名 `npu_dev://`/`soc://`/`litex://` 与 legacy harness paths 均从仓库/打包/测试/工具中删除；无 `--legacy-lxsl`/过渡 LXSL 路径；`software/pcie_boot_rom/` 与 `software/include/litenpu_abi.h`/`litenpu_hal.h` 保留。
- **〔增补 A-10 移交 → Phase 3B；执行澄清 E-02 修订〕v6 schema/validator + v4/v5 clean-reject 负向测试已存在**；**无 RTL 修改**（H1-H3 尚未开始）；所有门禁通过且缺陷复验为零。**v4/v5 接受路径的实际移除与 v6-only parser/emitter 切换在 Phase 4 随完整 v6 compiler+loader 落地**（Phase 3A 只要求 v6 schema/validator 与 clean-reject 负向测试；Phase 3B 不删除当前 v4/v5 接受路径；Phase 4 出口要求移除接受路径并端到端 clean-reject；目标仍为 Phase 8 前 v6-only）。

---

### Phase 3B — Legacy 硬删除与验证路径迁移（〔增补 A-11〕新增阶段，预计 3–5 天；〔执行澄清 E-01/E-02 修订〕）

**当前状态（2026-12-16）**：Phase 3B 清理与独立验证已完成，可纳入 Phase 3B 提交（本文件不声称 commit hash）：`V-STATIC-P3B` PASS 零剩余缺陷（`build/refactor/verify/P3B/static/report_r2.md`；`gen_contracts --check` OK；`check_layers` `findings=140 baselined=140 non_baselined=0`，47 baseline entries 0 unused/0 legacy；affected tests 65 OK；无 RTL/RTL-adjacent 修改；boot ROM 未变；v5/min4 接受路径保留至 Phase 4；Phase 3A v6 测试保留；0 untracked）；`V-SIM-P3B` PASS（delta `build/refactor/verify/P3B/sim/report_r2.md`，69 delta tests 0 failures/errors/skips；未变路径 prior full PASS `build/refactor/verify/P3B/sim/report.md` 27 modules/237 tests 0 failures/errors/skips；R1+R2-SIM fresh 0-ULP PASS 2 samples/24 bytes，real v6 HWTileDesc templates 3/192B relocs 12 plan_bytes 5312，mock-only labels；plan budget PASS；driver prod/mock builds 与 RV32 freestanding 11 sources PASS；strict C99/header include-order/py_compile/CLI help/import/boot ROM assets PASS；无意外 skip/无板级测试）。Phase 4/5/6/7/H1-H3/8 计划保持不变。

**目标**: 在 Phase 3A 契约冻结、R1 垂直切片与 **R2-SIM 仿真/主机生产路径 smoke** 均达成之后，执行 legacy 硬删除与验证路径迁移：删除 legacy LXSL/`software/src`/旧 runtime+scheduler headers/旧 URI 别名/legacy harness paths，使 Phase 4/5 能在"无 legacy 引用、无旧别名"的前提下推进。**〔E-09 clean-build〕** 不承担旧 bitstream/旧 package/旧编码/旧路径兼容义务；在 A-07 替代路径/验证 green 前提下，本阶段尽可能激进地删除 legacy-only 代码/测试/fixture/兼容 shim/baseline 例外/过时兼容文档。**Phase 8 之前不做任何板级测试**（E-01）；板级验证仅 Phase 8 `V-HW-FINAL`。**package ABI v4/v5 接受路径移除与 v6-only parser/emitter 切换不在本阶段**，而在 Phase 4 随完整 v6-only compiler+loader 落地（E-02），届时移除旧 reader/fallback/接受 fixture，仅保留旧版本/未知版本确定性拒绝（`LITENPU_ERR_BAD_ABI`）负向测试；目标仍为 Phase 8 前达成 v6-only。**〔E-07/E-08〕** 本阶段门禁保持 R1 + R2-SIM 仿真（无板卡）；**ADR-0014 的 H1-H3 不是 Phase 3B 前置门禁**（H1-H3 在 Phase 7 后执行），3B 不等待真实 HWTileDesc C mock backend/CommandRing 0-ULP（该项从 Phase 4 起为门禁），也不得声称硬件重叠。

**前置门禁（不满足不得启动）**:
1. Phase 3A 出口条件全绿（含 `V-STATIC-P3A` / `V-SIM-P3A`，按 E-07 修正的真实 HWTileDesc/能力门禁口径）。
2. **R1 绿**：最小垂直切片 `--tiers ir,emulator,mockplan` 下 0-ULP 全等（串行 mockplan 允许），且不链接 `software/src`、不复用 runtime layout primitives。
3. **R2-SIM 绿（E-01 取代原 R2 板级门禁）**：仿真/主机生产路径 smoke 0-ULP（R1 + fast sim/host 新 plan/runtime 生产路径，不依赖 LXSL/`software/src`，无板卡依赖）；未通过则保持旧路径可用并推迟 3B，不得执行删除；本阶段**不要求**板级证据（板级仅 Phase 8 `V-HW-FINAL`）。
4. 删除 PR 必须携带"删除后仍可跑 R1 + R2-SIM"的复跑日志（§2 约束 11 / A-07）。

**删除清单（〔执行澄清 E-02/E-09 修订〕不含 v4/v5 接受路径）**: `firmware/legacy_lxsl/`、`deploy/legacy_lxsl.py`、`LXSLClient` / framed serial scheduler parser / transport、legacy job scheduler ABI v2、`software/src/`、`software/__init__.py` deprecated helpers、`software/include/litenpu_runtime.h`、`software/include/litenpu_scheduler.h`、legacy URI 别名（`npu_dev://` / `soc://` / `litex://`）、legacy harness paths（`c_sw`/`migen_sim`/`xsim`/`fpga` 中依赖旧 runtime/LXSL 的实现与测试；无独立价值的 legacy-only 路径在 A-07 替代/验证 green 前提下直接删除，其余迁移到 `mockplan` / 新 plan/runtime/mock/emulator）；同时尽可能激进删除 legacy-only 测试/fixture、兼容 shim、`tools/` 中 legacy baseline 例外/过时工具文档与旧兼容文档/帮助文案；**保留** `software/pcie_boot_rom/` 与 `software/include/litenpu_abi.h` / `litenpu_hal.h`。**不删除当前 v4/v5 package 接受路径**（driver/common/emulator 的 v4/v5 接受在 Phase 4 随 v6-only compiler+loader 移除；3B 保留 Phase 3A 产出的 v6 schema/validator + clean-reject 负向测试保持绿；clean-build 下不保留任何旧版本兼容承诺/接受 fixture）。

**回滚语义（〔增补 A-11/E-01/E-09〕修正 §4 引言中的"每阶段可独立回滚"）**:
- Phase 3A 可独立回滚（纯加法）。
- **Phase 3B 不可独立回滚**：回滚 = `git revert` 删除提交 **且** 重跑 R1 + R2-SIM 证明恢复后的当前树路径仍可用（clean-build 下不承诺旧 bitstream/package 兼容；无板级前置；原 R2 板级措辞已由 E-01 取代）。据此，§4 引言的"每阶段可独立回滚"新增这一条例外。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-BUILD` | 执行删除清单（不含 v4/v5 接受路径）；更新 `setup.py` / source manifest / Makefile / install 规则 / 帮助文案；清理 legacy baseline 例外、legacy-only 测试/fixture/兼容 shim 与过时工具/兼容文档；保留 boot ROM 与两个必需头 | 删除提交 + 打包一致性 |
| `IMP-TEST` | 删除或迁移受影响的测试与 tier：把 `c_sw`/`migen_sim`/`xsim`/`fpga` 的旧 runtime/LXSL 依赖替换为 `mockplan` / 新 plan/runtime/mock/emulator 或按 §5.3 显式移除并在 `test/README.md` 记录（禁止静默 skip）；删除仅依赖 legacy 栈/旧兼容行为的测试与 fixture（替代路径 green 前提 A-07）；v4/v5 接受路径及其测试移除仍随 Phase 4（E-02）；保持 Phase 3A v6 schema/validator + v4/v5 clean-reject 负向测试绿（实际接受路径移除/端到端验证在 Phase 4） | 迁移/删除后的 tier 与文档 |
| `IMP-ARCH` | 更新 `doc/COMPATIBILITY.md`（hard removal / clean-build 契约）、`doc/PRODUCTION_INVENTORY.md`、`doc/ARCHITECTURE.md`，ADR-0012 保持 Accepted；确认无 legacy/旧别名/旧兼容承诺/过时兼容声明残留（v4/v5 接受路径移除仍按 Phase 4 记录，不虚报已完成）；保留 B1 文档门禁状态 | 文档同步 |
| `V-STATIC-P3B` | 全仓 grep 无 legacy 引用 / 无旧 URI 别名 / 无 legacy harness paths；`docs/`、`demo/`、`adapters/`、`bench/`、`deploy/` 无 legacy 残留；打包不含 legacy；legacy-only 测试/fixture/兼容 shim/baseline 例外/过时兼容文档已清理；Phase 3A v6 schema/validator + v4/v5 clean-reject 负向测试存在且有效；**无 v4/v5 接受路径移除声明**（该项归 Phase 4 检查）；**无 RTL 修改** | 静态验收报告 |
| `V-SIM-P3B` | R1 + R2-SIM 复跑绿；构建矩阵（默认 Linux 用户态 / 裸机 RV32 / host mock）；Phase 3A v6 schema/validator + v4/v5 clean-reject 负向测试仍绿（不要求此时 loader 已拒绝 v4/v5；实际切换在 Phase 4）；skip 审查；无板级测试 | 仿真验收报告 |

**出口条件**: 仓库 / 打包 / 测试 / 工具无 legacy 引用、无旧 URI 别名、无 legacy harness paths；legacy-only 测试/fixture/兼容 shim/baseline 例外/过时兼容文档已按 A-07（替代/验证 green 前提）清理；`software/pcie_boot_rom/` 与 `software/include/litenpu_abi.h`/`litenpu_hal.h` 保留；**R1 + R2-SIM 在删除后仍绿**（无板卡依赖）；Phase 3A 的 v6 schema/validator + v4/v5 clean-reject 负向测试仍绿；**package ABI v4/v5 接受路径/旧 reader/fallback/接受 fixture 移除 + v6-only parser/emitter 切换为 Phase 4 硬门禁**（Phase 4 要求完整 v6 compiler+loader + v4/v5/未知版本 clean-reject 端到端负向测试，旧版本确定性拒绝 `LITENPU_ERR_BAD_ABI`；目标 Phase 8 前达成 v6-only，见 E-02/E-09）；无 `--legacy-lxsl`/过渡硬件路径；**无 RTL 修改**。原 R2 板级 PASS/BLOCKED 出口条款已被 E-01 取代（Phase 8 前不做板级测试）。

---

### Phase 4 — Compiler pass pipeline 重构与 compiler 软件 MF 修复（预计 2–3 周）

**目标**: 基于 Phase 3 的 canonical tensor/layout 契约与不可变 `ExecutionPlan`，消除 compiler 边界/padding/常量/诊断隐性逻辑，实现 v6-only package 输出与 compiler 软件 MF 修复。**〔执行澄清 E-02/E-09 clean-build〕** 本阶段实现完整 v6-only compiler+loader，并**移除当前 package ABI v4/v5 接受路径**（`LITENPU_PKG_ABI_VERSION_MIN`/旧 reader/旧编码 fallback/接受 fixture）；v4/v5/未知版本在解析前端到端确定性拒绝（`LITENPU_ERR_BAD_ABI`），出口要求 clean-reject 负向测试（无 v4/v5 接受 fixture/旧兼容接受测试）；clean-build 下不承担旧 bitstream/旧 package/旧编码兼容义务，当前 bitstream↔当前 package 仅由 `feature_mask`/`required_features`/`hw_geometry` 配对并确定性拒绝不匹配（`LITENPU_ERR_HW_CAPS_MISMATCH` 等）；目标在本阶段结束时达成 v6-only（最终 Phase 8 验证确认无 v4/v5/旧版本接受路径）。

> **Phase 4 当前状态（2026-12-16，工作树实现完成；独立 `V-STATIC-P4` 与 `V-SIM-P4` 均 PASS 零剩余缺陷；Phase 4 已就绪，可纳入 Phase 4 提交 — 不宣称 commit hash）**：Phase 0/1/2/3A/3B 已提交（`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`）。工作树中的 Phase 4 实现包含：
> - **v6-only 单版本 ABI**：`LITENPU_PKG_ABI_VERSION=6`；移除 `PKG_ABI_VERSION_MIN`/v4–v5 接受路径/旧 reader/`PackageHeader`/v5 trailer/prepack/layout64/`serialize_package`；`common.py` 清理；`spec/capability_geometry.json` v6 化，`spec/plan_contract.json` `limits.max_template_bytes=65536`（生成物同步）。
> - **Compiler**：显式 `compiler/passes/*`（11 模块）+ `LoweringContext`/`PassDiagnostics` 管线；`geometry.py`/`capabilities.py` 单一真源；diagnostics schema v1 + `--strict-hw` + `--json-diagnostics`/`--diagnostics-json`；padded-op 统计（逻辑/有效行/N-K/raw ONNX）；MF-02/07/11 修复与 metadata constraints；完整 v6 plan 发射：LCP2 `CONSTANTS`（128B `LOP1` `OpRecord`、64B `V6IoRecord`、weights/epilogue/params/aux/op_records/io_records）、canonical tensors/buffers/accesses、全部算子族必需代理的真实 64B `HWTileDesc` 模板 + width32 relocs + width64 `OP_SET_BASE` 绑定、由区间冲突推导的 `waits_on` 与统计、单 plan、`hw_geometry`/`source_op_index`/`NAMES`、`tile_loop.pipe_depth=0`；W4 `GROUP_SYM`/per-channel 与紧凑输出 buffer bounds 修复。
> - **Oracle/Packer/Harness**：clean-room v6 numpy oracle `compiler/emulator.py`（仅 package bytes，不导入 plan/layout/emitter；v4/v5/unknown 干净拒绝；golden provenance 显式 refreeze `package_abi_version=6`，冻结 `.bin` 不变）；v6-only packer/CLI/metadata/C header；`ir`/`emulator`/`mockplan` 三 tier 全 v6（`mockplan` 覆盖完整 v6 计划：LCP2/OpRecord/IO、真实模板/reloc/compact/W4 0-ULP，必需 5 代理与 W4 代理三 tier 通过；`mockplan` 已覆盖完整 CPU/layout opcode（含 `CONV_TRANSPOSE2D`/`RESIZE_BILINEAR`/`GROUPNORM`/`WHERE_SELECT`/`PRELU`/独立 `QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`），真正未知/不支持的 opcode 明确抛错不静默跳过；模型矩阵 `test/model_matrix` 保留一个已有 opt-in `LITENPU_MATRIX_SIM` skip；全 41 行 3-tier 扫描通过 41/41（`failed_models=0`、`checked_bytes=37404`、0-ULP，`build/refactor/P4/WP5C/full/report.json`）；独立 `V-STATIC-P4`/`V-SIM-P4` 验证 PASS 零剩余缺陷（`build/refactor/verify/P4/static/report_r2.md`、`build/refactor/verify/P4/sim/report_r2.md`/`report_r3.md`），Phase 4 已就绪可提交 — 不宣称 commit hash）。
> - **C runtime/loader**：零分配 v6 loader/view/binder `driver/common/litenpu_plan_loader.c/.h`；`litenpu_model_load_buffer`/`litenpu_runner_create`/session v6-only load/validation/info/IO/caps/admission；v4/v5/unknown 在 payload 解析前干净拒绝 `LITENPU_ERR_BAD_ABI`；生产执行 API（session/runner/async/batch/delegate、ORT/ET 执行、baking、运行时 prepack staging、demos）确定性返回 `-9 LITENPU_ERR_UNSUPPORTED_OP`（Phase 5 deferral），runtime tests 以 `-9`/干净 deferral 断言；C mock backend/default CommandRing 真实 64B `HWTileDesc` 0-ULP 最小子集探针由 `test/test_plan_executor_serial.py` 覆盖（完整 serial executor/context/scheduler 属 Phase 5）。
> - **Tests/Docs/Policy**：测试迁移到 v6（63 个根 `test/test_*.py` 文件）；删除 `test/pkg_compiler/`、`test/test_runtime_u6.py`、`test/c_fixtures/pkg_header_check.c` 与 v4/v5 接受 fixture；新增 `test_pass_pipeline`、`test_layout_normalize_full`、`test_plan_emitter_full`、`test_plan_buffer_bounds`、`test_w4_layout_fix`、`test_emulator_v6`、`test_v6_only_package`、`test_plan_loader`、`test_schema_loader_parity`、`test_plan_executor_serial`、`test_v6_clean_reject_e2e`、`test_compiler_diagnostics`、`test_strict_hw_cli`、`test_harness_v6`、`test_model_matrix` 3-tier、更新的 `test_step_kind_coverage`、golden refreeze 等；测试经济性/test-agent 纪律已加入 AGENTS/test README/本计划。Phase 4 实现与验证证据位于 `build/refactor/P4/*` 与 `build/refactor/verify/P4/`；**独立 `V-STATIC-P4`/`V-SIM-P4` 均已 PASS 零剩余缺陷**（`V-STATIC-P4`：`build/refactor/verify/P4/static/report_r2.md`，原始 `report.md`；静态门禁 `git diff --check`、`gen_contracts --check`、`check_layers` 138/138/0、strict C99/key py_compile、无 RTL/target 修改均 PASS；`V-SIM-P4`：`build/refactor/verify/P4/sim/report_r2.md` 与 `report_r3.md`，原始 `report.md`；最终 emulator flags delta fresh 19/19 tests 0 skips、manifest SHA 与 emulator 匹配、冻结 `.bin` 不变；按政策复用先前 fresh 证据：core gate 238 pass + 一个已记录 opt-in `LITENPU_MATRIX_SIM` skip、R1/R2-SIM 3-tier 0-ULP 2 samples/24B、required-5/full-41 matrix 3-tier 0-ULP 41/41、C mock CommandRing 0-ULP、plan budget、build matrix prod/mock/kernel/RV32/boot ROM syntax；无板级测试/无大 `migen.sim`）；Phase 4 已就绪，可纳入 Phase 4 提交（不宣称 commit hash）。

> **〔增补 A-12〕Phase 4 附加约束**
> 1. **oracle 独立性与 v6 发射并行要求**: `compiler/emulator.py` 与 `test/golden/` 语料不得复用 Phase 5 的 `driver/common/layout/` primitives 与 cmd/descriptor emitter（§2 约束 9）。`V-STATIC-P4` 必须显式检查 import 方向，`V-SIM-P4` 必须报告 oracle 对照结论。
> 2. **跨阶段合并顺序固定**: **v6 package 格式 + loader（Phase 4）先合，plan executor 行为（Phase 5）后合**；任何 PR 不得同时修改 ABI 格式与执行语义（§2 约束 5 的跨阶段补充），以免契约破坏点无法二分定位。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-COMP` | 拆分 `lowering_passes.py`/`lowering.py`/`onnx_frontend/context.py` 为显式 pass pipeline（entry binding、`layout_normalize`、pad elimination、concat/slice、transpose、weight plan、arena plan、fallback diagnostics），每 pass 独立 IR 输入输出、`LoweringContext`/`PassDiagnostics`、无全局状态；按 ADR-0011 实现 canonical `lp_tensor_desc_t` 构造与 `layout_normalize` + ExecutionPlan plan builder（冻结 layout/stride/tail/padding/prepack/quant、闭合 `lp_step_kind_t` 步骤、memory/arena/BO/lifetime plan 与诊断）；统一 `geometry.py`/`capabilities.py` 并在编译期拒绝不支持组合；MF-02 prepack metadata/binding 完善；MF-07 strided/M=1/GLOBAL_*POOL planner、K-tail neutral `in_zp`、移除多余 pad_2d/im2col prepass；MF-08 软件侧 strided output contract〔增补 A-17；E-07 修订：并在此层实现 **真实 64B `HWTileDesc`（16×u32，32-bit 偏移 + `AddrSpaceID`/`BASE_REG`/`OP_SET_BASE` 绑定）descriptor 模板发射器与 `lp_reloc_t` 重定位表发射**（地址无关产物，禁止 LPT1 作为硬件模板），该职责自 Phase 5 `IMP-RT` 移入；同时落实 A-18 的单 plan 发射与 `PLAN_DIRECTORY` 预留〕〔增补 A-20/A-21/A-22；E-07 修订：并交付 **tile 级 plan 发射**（每 tile 的模板/reloc 区间）、step 的 `engine_id`（执行资源分类）与 `waits_on`（静态依赖/顺序）生成、`hw_geometry` 指纹写入、`source_op_index`/`NAMES` 发射；**step kind 不得新增**（§2 约束 13），覆盖率矩阵必须保持全绿〕〔增补 A-23/A-24；E-07 修订：`waits_on` 必须由 arena 区间冲突分析**推导**（附推导统计：依赖边数 / 静态潜在可重叠 step 对数 / 被消除的伪依赖数），ABI v3 默认发射 `tile_loop.pipe_depth=0`（不发射硬件不支持的跨 tile 流水；`pipe_depth>0` 仅在未来能力/模拟器契约下受控并保留负向校验）〕；MF-11 arena 按实际有效行/stride 规划；MF-04/05/06/09/10/12 仅输出约束/metadata/诊断（H1-H3 新 RTL 路径按 ADR-0014 在 Phase Hn 接入能力门禁，Phase 4 不实现 RTL 新功能）；padded-op 统计分逻辑/有效行/N-K 口径；CLI 支持 `--strict-hw` 与 JSON diagnostics；**只发射 package ABI v6，不发射 v4/v5；诊断 JSON 不序列化派生 ratio**（E-02/E-03） | 显式 pass pipeline、layout_normalize/plan builder/ExecutionPlan、真实 HWTileDesc 模板/reloc、capability/geometry、诊断与 compiler MF 修复 |
| `IMP-RT` | MF-03/ABI v6：评审未跟踪实验测试；按 ADR-0010（经 ADR-0012 修订）与 ADR-0011 实现**单版本 ABI v6** 常量/ExecutionPlan/tensor layout/quant section 目录格式与 loader/runner/打包校验（CRC/越界/重叠/边界/hash/静态池统计）〔增补 A-17/A-18；E-07：loader 负责 **真实 HWTileDesc 模板/reloc 表解析与 patch**、`bo_slot` 到 `AddrSpaceID`/`BASE_REG`/`OP_SET_BASE` 绑定规则、plan 基数校验（`LITENPU_ERR_PLAN_COUNT`）、dangling/越界/重复 reloc 拒绝；**不得**从 plan 语义重算 descriptor〕〔增补 A-21/A-22：loader 增 `hw_geometry` 逐字段比对、`required_features` 能力检查与未知 step kind 拒绝；load 期增设备内存准入检查（A-22c）；ABI v3 不支持 `pipe_depth>0`/未支持能力计划确定性拒绝；真实 HWTileDesc 模板经 C mock backend `mock_step_cmdq`/CommandRing 路径 0-ULP 验证〕；**仅接受 v6，移除当前 v4/v5 接受路径（`LITENPU_PKG_ABI_VERSION_MIN`/旧 reader/旧编码 fallback/接受 fixture），v4/v5 旧包与未知版本在解析前确定性拒绝（`LITENPU_ERR_BAD_ABI`），不实现 v4/v5 兼容/回退/旧 reader**；〔E-09 clean-build〕当前 bitstream/package 仅按 `feature_mask`/`required_features`/`hw_geometry` 配对，不匹配确定性拒绝（`LITENPU_ERR_HW_CAPS_MISMATCH` 等），不保留旧版本兼容接受测试；区分编译器常量折叠/零权重 GEMM 拒绝与合法用户全零权重；ABI v6 独立 PR | MF-03/ABI v6 loader/runner、v6-only 与 v4/v5 clean-reject 负向测试、真实 HWTileDesc/reloc 绑定与 C mock backend/CommandRing 路径 |
| `IMP-BUILD` | 更新新 compiler 模块/目录的 `setup.py`/打包规则；确保 `litenpu.compiler` 公开 API 可安装导入且无 legacy 模块/路径 | 打包更新 |
| `IMP-TEST` | pass 单测、diagnostics snapshot、capability matrix、layout/ExecutionPlan parity 与 plan 校验测试、family smoke（`test/model_matrix/run_matrix.py --tiers ir,emulator,c_sw`，c_sw 必须基于新 plan/runtime/mock/emulator 而非旧 `software/src`）、MF-02/03/07/11 模型级 0-ULP、**v6-only 正向 0-ULP 与 v4/v5/未知版本端到端 clean-reject/损坏包测试（不保留 v4/v5 接受 fixture）**、结构指标对比 P0 baseline；**〔E-07〕新增/强化真实 HWTileDesc 模板 + reloc + `OP_SET_BASE`/`BASE_REG` 地址无关性测试与至少一处经 C mock backend/default CommandRing（`mock_step_cmdq`/`litenpu_mock_exec_tile_desc`）的 0-ULP 证据；`test_plan_schedule.py`/`test_tile_pipeline.py` 在真实模型上按静态/顺序/负向口径运行（非硬件重叠证据），含 ABI v3 `pipe_depth>0` 确定性拒绝负向测试** | 测试与指标报告 |
| `V-STATIC-P4` | 检查 pass 边界/无全局状态；审核 geometry/planner/arena/footer/CRC/version 逻辑与 ExecutionPlan/canonical tensor/layout 契约一致性；检查诊断准确性；compiler 不依赖 runtime/adapters/RTL；**v6-only 与 v4/v5 clean reject 规则，无 v4/v5 接受路径/兼容/接受 fixture**；**〔E-07〕真实 HWTileDesc 16×u32 模板/reloc/BASE_REG/OP_SET_BASE 对齐，无 LPT1 伪模板；`engine_id`/`waits_on` 未映射硬件队列/等待位；无假重叠宣称**；无 legacy 引用；无绝对路径；无 RTL 修改 | 静态验收报告 |
| `V-SIM-P4` | 运行 pass 单测、emulator/c_sw 0-ULP、family smoke、v6 package + v4/v5/未知版本端到端拒绝及损坏包测试、`--strict-hw` CLI、结构指标 diff；**〔E-07〕真实 HWTileDesc C mock backend/CommandRing 0-ULP、reloc 地址无关性、静态 waits/冲突闭包与反向证明、`pipe_depth>0` 拒绝负向测试**；仅当确实触及 HW 描述符契约时做单样本定向 xsim；禁止慢速大图 `migen.sim`；审查 skip | 仿真验收报告 |

**出口条件**: compiler 模块依赖规则通过；`layout_normalize`/plan builder/ExecutionPlan 与 canonical tensor/layout 契约一致；MF-02/03/07/11 及软件侧 enabler 诊断测试通过；**单版本 ABI v6 0-ULP 与结构校验通过；当前 v4/v5 接受路径/旧 reader/旧编码 fallback/接受 fixture 已移除；v4/v5/未知版本端到端 clean rejection 负向测试通过（`LITENPU_ERR_BAD_ABI`，无 v4/v5 接受/兼容/接受 fixture）**；快速 0-ULP 全绿；无 legacy 引用；〔E-09 clean-build〕无旧 bitstream/旧 package/旧编码兼容义务，仅当前 bitstream↔当前 package 配对并确定性拒绝不匹配；目标 v6-only 在本阶段达成（E-02/E-09）。
- **〔增补 A-21；E-09〕**: 发射出的 plan 为 tile 级且 `hw_geometry` 指纹写入正确；换 `TILE_M`/`SIMD_K` 的当前 bitstream 与不匹配 package 组合被**逐字段拒绝**（`LITENPU_ERR_HW_CAPS_MISMATCH` 等，不是静默算错；不承诺旧 package 兼容）。
- **〔增补 A-22〕**: step-kind 覆盖率矩阵在**真实模型矩阵**上全绿（不是仅 micro 用例）；`source_op_index`/`NAMES` 可从诊断输出反查到层名；model load 的容量不足在 load 阶段确定性失败并带需求/可用数值。
- **〔E-07 修订，取代 A-20 硬件重叠门禁〕**: 删除“plan 中至少存在一处 compute 与 DMA 重叠”和“真实模型 `pipe_depth ≥ 2`”硬门禁（冻结 ABI v3 单核单 ring 单引擎不可能实现）；保留静态 plan 可重叠候选统计/诊断（`overlap_potential_ratio` 不作为硬性 >0 目标）；`test_plan_schedule.py` 在真实模型上验证静态 waits/冲突闭包/负向用例与按序提交语义（mock/静态等价，不宣称硬件并行）；真实模型以 `engine_id` 资源分类和 `waits_on` 静态依赖为契约。
- **〔增补 A-23；E-07 保留〕**: 全部 plan 的 `waits_on` 均由区间冲突分析产出（无手写兜底）；冲突闭包校验在**真实模型矩阵**上全绿，且"清空 `waits_on` 必须被拒绝"的反向证明通过——否则说明依赖是写死的串行而非推导的。
- **〔E-07 修订，取代 A-24 硬件流水门禁〕**: `tile_loop` schema/校验在真实模型上有效，ABI v3 默认/可执行 `pipe_depth=0`；`pipe_depth>0` 在目标 ABI v3 编译或加载期确定性拒绝/诊断（schema/mock-only 契约保留），`tile_workspace` 份数与 $K$ 的相容性由 validator 校验；不再要求真实模型 `pipe_depth≥2` 或硬件 tile 流水。
- **〔E-07 真实 HWTileDesc/reloc 门禁〕**: 真实模型矩阵发射的 `TEMPLATES` 为 16×u32 `HWTileDesc`（32-bit 偏移 + `AddrSpaceID`/`BASE_REG`/`OP_SET_BASE` 绑定），`test_reloc_contract.py` 与 C mock backend/CommandRing 路径 0-ULP 通过；不得存在 LPT1 伪硬件模板或 runtime 语义 lowering；`hw_geometry` 逐字段拒绝、v6-only 与 v4/v5 clean-reject 负向测试（E-02/E-09，无旧版本接受 fixture/reader/fallback）保持硬门禁；plan/descriptor 预算（A-06）按真实模板/reloc 统计报告。

---

### Phase 5 — Runtime core 拆分与 runtime 软件 MF 修复（预计 3–4 周）

**目标**: 把 `driver/common` 变为上下文清晰、可并发演进的 runtime core，实现 `ExecutionPlan` validator/executor 与纯 layout ops，并完成 runtime 性能修复。Phase 3B 已删除 `software/src`/legacy LXSL（E-02），本阶段不再有 legacy 迁移项；验证使用新 plan/runtime/mock/emulator，**Phase 8 前不做板级测试**（E-01）。

> **〔增补 A-11；执行澄清 E-01/E-02 修订〕前置状态与偏离处置**: 本阶段开始时 Phase 3B 应已完成（`software/src`/LXSL 已删除，R1 + R2-SIM 仿真生产路径 smoke 绿；无板级前置）。若 3B 因 R1/R2-SIM/3A 门禁未通过而未执行，本阶段的验证链路**必须继续走旧 `software/src` 参考**（严禁"旧新两套都不在"），并在 Phase 5 出口报告中把该偏离显式登记；该偏离须经用户书面批准，且必须在 Phase 8 `V-HW-FINAL` 之前消除。另〔增补 A-05〕：本阶段新建的 `driver/common/layout/` primitives 不得被 numpy oracle 复用，且 `V-STATIC-P5` 必须检查该 import 方向。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-RT` | 拆分 `runner/session/cmd_builder/cpu_fallback/bo/scheduler/weight_pack/diag` 为清晰模块与内部头；落地 device/model/session/runner/slot 上下文与所有权（model 拥有不可变 package/ExecutionPlan/tensor descriptors + **共享权重/常量 BO**，runner 为 plan executor，slot 拥有 workspace/BO refs/fence）；落地 **ExecutionPlan validator/executor**：只加载/校验/执行 v6 冻结 plan，不重新推导 geometry/layout；实现 pure layout primitives 模块（`driver/common/layout/`，copy_strided/pad_tail/transpose/compact_rows/quantize/dequantize/im2col/pad）；CPU fallback/operator math 与 layout handling 分离；`session_io` 为唯一 user tensor↔canonical descriptor 边界；cmd/descriptor emitter 归 compiler〔增补 A-17 修订：**该 emitter 已移至 compiler 侧（Phase 4 `IMP-COMP`）**；本阶段只保留 reloc 应用器 + load 期解析校验 + `OP_SET_BASE`/BASE_REG 地址绑定，禁止在 runtime 内做语义 lowering〕；禁止动态 hook/callback（闭合 enum/static table）；baked/stream descriptor 全路径分离（static/heap/mock/kernel 相关路径分别验证）；静态池改 allocator/pool 接口；移除业务代码 `g_static_*`/`preferred_core` 等隐藏全局状态、`getenv()`、弱符号注册与散落 `#ifdef LITENPU_PROFILE_*`；实现 per-context arena/BO/step/fence/stats〔增补 A-19：外部统一称 execution context（`litenpu_context_t`），`slot` 仅作内部实现名；实现 ADR-0007 公开 context API 形状与并发规则：N context 并发安全、同 context 并发返回 `LITENPU_ERR_BUSY`、销毁/取消/超时语义、session 1-context 糖等价〕；**〔E-07/ADR-0013 修订，取代 A-20/A-24 硬件派发/流水轮转任务〕** 执行器按冻结 plan 的 step 数组顺序机械提交每个 tile 的真实 64B `HWTileDesc` 到单核 in-order `CommandRing`（或 CPU step 到 host/fallback）；`engine_id` 仅选择执行资源分类/`HWOpMode` 或 CPU；`waits_on` 只做静态校验/顺序依赖（不动态构造、不映射硬件屏障/等待位、不插假等待）；ABI v3 对 `tile_loop.pipe_depth>0`/不支持的并发计划在 load 期确定性拒绝（按修订 ADR-0011/0013 为 `LITENPU_ERR_UNSUPPORTED_OP`；仅 mock/future capability，不得静默执行并宣称流水）；load 期 **冲突闭包复核**与 compiler 推导独立实现（任一侧不一致即失败）；**按 ADR-0013 落地运行期设备调度器策略**：per-core ring/job slot/fence/deferred/streaming 语义、ring/队列满的确定性错误码与背压、优先级仅 admission order（无抢占）/公平性与 aging 策略、核心放置（`feature_mask`/`preferred_core`/负载轮转/`max_inflight_dma_cores`/onchip 每核亲和）；**多模型驻留准入**（load 期 OOM required/available、并发加载原子性、明确不做隐式 eviction 或按 ADR-0008/0013 冻结策略、destroy 释放、mmap/pool 复用）；context workspace 设备级准入与隔离；**in-flight BO pin/refcount 全 profile**（static/heap/mock/裸机/内核一致，`litenpu_bo_free` 返回 `LITENPU_ERR_BUSY`，fence retire/fail/cancel-drain 释放）；取消/超时/看门狗/整核 reset 的作用域与同核 co-resident context 的 `CORE_RESET` 传播清理；并发/取消/超时/销毁语义；MF-01 最终确认；MF-14 batch/async/multi-context/multi-core/宿主 CPU fallback 与外部 feeder 流水（不再以设备多引擎重叠为目标，不支持时显式诊断）；MF-15 def-use/liveness direct IO 判定；MF-16 `litenpu_bo_sync_range` 精确 dirty range 合并、跳过 unused onchip BO、减少 BO 数；MF-17 融合 blocked/vectorized layout+quant、去除 staging 双拷贝（保持混合 dtype INT32 tokens）；MF-11 runtime arena bounds 校验；MF-26 C W4 packer 与 compiler 规则 parity | 拆分后的 runtime core、plan validator/串行 executor、pure layout ops、context/调度器/驻留/BO pin、MF-14/15/16/17/26 修复、profile hooks |
| `IMP-TEST` | slot/lifetime/concurrency/repeat/batch 0-ULP 测试（基于新 runtime/mock/emulator，无 `software/src`/LXSL 依赖）；layout algebra C/emulator parity 与 plan 执行/校验测试；抽取/复用现有 sanitizer 构建 helper（ASAN/UBSAN/TSAN）；bare-metal 静态池 RV32 编译与 freestanding 符号检查；结构性能 gate `test_perf_structures.py`；profile phase counter 测试；确认 `c_sw`/`bench/runners` 测试链路使用新 plan/runtime/mock/emulator；**〔E-07/ADR-0013〕新增并运行**：`test_runtime_scheduler.py`（多 context/多 model 提交顺序、队列深度/满/背压错误码、priority admission/aging/公平性、`preferred_core`/`CORE_ANY`/`max_inflight_dma_cores`、多核放置、deferred 取消 vs in-flight 整核 reset 作用域、timeout/watchdog/`CORE_RESET` 传播、kernel/user scheduler 策略一致性）、`test_model_residency.py`（load admission OOM required/available、model-owned 权重共享 N context 不重复分配、并发加载原子性、destroy 释放、无隐式 eviction/显式策略、context workspace admission/隔离/onchip per-core）、`test_bo_pin_lifecycle.py`（static/heap/mock/裸机/内核在飞 BO free→`BUSY`、cancel/timeout/reset 后释放、descriptor/BO lifetime）、`test_context_concurrency.py`（ADR-0007 矩阵）、`test_plan_executor_serial.py`（真实 HWTileDesc 顺序执行 0-ULP、`engine_id` 仅分类不并发、`waits_on` 静态校验/清空拒绝、ABI v3 `pipe_depth>0`/不支持能力计划确定性拒绝）；**保留 `test_plan_schedule.py`/`test_tile_pipeline.py` 为 static/schema/mock-only + ABI v3 unsupported 负向测试，明确不作硬件重叠/流水证据** | 测试、sanitizer/RV32 检查、调度器/驻留/BO pin/串行执行器测试、结构指标门禁 |
| `IMP-PLAT` | 适配 bare-metal/mock backend 的 pool、range-sync、fence/IRQ 接口与 in-flight pin/取消/reset telemetry；不改 RTL | backend 对齐变更 |
| `V-STATIC-P5` | 检查 runtime core 两 profile 约束（bare-metal 无 POSIX/malloc/平台宏；hosted 允许注入 hooks）；检查无隐藏全局状态、无新增 `getenv`/弱符号；检查 descriptor 所有权全路径无别名/无 orphan、MF-14/15/16/17 逻辑与 bounds、profile 默认无开销、内部头依赖边界；检查 plan executor 不推导 geometry/layout、layout 逻辑仅在批准模块、session_io 唯一边界、无动态 hook/callback；**〔E-07〕检查串行 plan executor/`engine_id` 资源分类/`waits_on` 静态语义、无假重叠/假硬件队列/假流水宣称、无 `pipe_depth>0` ABI v3 静默执行、调度器/驻留/BO pin/cancel/reset 契约按 ADR-0013 落地**；检查无 legacy 引用；检查无 RTL 修改 | 静态验收报告 |
| `V-SIM-P5` | 全量快速 0-ULP（emulator + 新 runtime/mock/emulator 后端测试；不使用旧 `software/src`/LXSL）；重复/批次/并发/生命周期/负向测试；`test_runtime_scheduler.py`/`test_model_residency.py`/`test_bo_pin_lifecycle.py`/`test_context_concurrency.py`/`test_plan_executor_serial.py` 全绿；`test_plan_schedule.py`/`test_tile_pipeline.py` 静态/负向口径通过且无假重叠证据；ASAN/UBSAN（可选 TSAN）主机构建；bare-metal RV32 编译；结构/调度器性能 gate 对比 P0 baseline 与 §5.7 目标；必要时单样本定向 xsim；审查 skip；禁止慢速大图 `migen.sim` | 仿真验收报告 + 指标对比 |

**出口条件**: 巨型文件拆分完成且模块边界清晰；ExecutionPlan validator/executor + pure layout ops + session_io 边界实现并验证；MF-14/15/16/17/26 验证通过；结构指标相对 P0 改善；bare-metal/hosted 均通过；所有测试/验证链路使用新 runtime/mock/emulator，无旧 LXSL/`software/src` 依赖（已于 Phase 3B 删除，E-02）。
- **〔增补 A-17；E-07 修订〕**: reloc 应用器在 static/heap/mock 三路径落地（真实 64B `HWTileDesc` 模板 + 32-bit 偏移/space 绑定 + `OP_SET_BASE`/`BASE_REG`）；`test_reloc_contract.py` 全绿（不同 BO 基址下逐位相等）；runtime 侧不存在任何 descriptor 语义重算代码（`V-STATIC-P5` 显式 grep 检查）。
- **〔增补 A-19；E-07 保留〕**: `litenpu_context_t` 公开语义落地；`test_context_concurrency.py` 全绿（N context 并发 0-ULP、同 context 并发返回 `LITENPU_ERR_BUSY`、销毁时在途语义、workspace 隔离）；`session` 作为 1-context 稳定糖的行为等价性测试通过。
- **〔E-07 修订，取代 A-20 不可达门禁〕**: 单核 ABI v3 串行执行器落地并通过 `test_plan_executor_serial.py`（真实 HWTileDesc 顺序提交 0-ULP、`waits_on` 清空拒绝、ABI v3 不支持 `pipe_depth>0`/并发计划确定性拒绝）；`test_plan_schedule.py` 仅作静态/schema/mock 顺序等价 + 冲突闭包/负向证明，不宣称硬件并行；§5.7 不再要求设备侧“重叠率>0”或重叠相关 cycles/GOPS 硬目标，改为可达软件开销/多核/队列/驻留/准入指标达标。
- **〔增补 A-23；E-07 保留〕**: load 期冲突闭包复核与 compiler 侧推导**独立实现**且结果一致；负向用例（人为制造 WAW/WAR）在真实 handler 路径上被拒绝。
- **〔E-07/ADR-0013 新增，取代 A-24 硬件流水门禁〕**: `test_runtime_scheduler.py`、`test_model_residency.py`、`test_bo_pin_lifecycle.py`、`test_plan_executor_serial.py` 全绿；多模型 load admission OOM（required/available）、model-owned 共享权重 BO、context workspace 设备级准入/隔离、BO in-flight pin/free→BUSY、取消/超时/看门狗/整核 reset 作用域与 `CORE_RESET` 传播、多核放置/多核并行与队列背压/公平性按 ADR-0013 验收；`tile_loop.pipe_depth>0` 在 ABI v3 确定性拒绝（mock-only 契约不作硬件证据）；§5.7 的软件开销/多核/队列/准入指标达到阶段前填定目标（板级证据按 E-01 仅 Phase 8 `V-HW-FINAL`）。

---

### Phase 6 — Adapter 薄化与 adapter 软件 MF 修复（预计 1–2 周）

**目标**: adapter 只做框架薄适配；IO/layout/quant/fallback 规则归统一 runtime/compiler 契约与 canonical descriptor/pure layout primitives。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-ADP` | ORT/ET runtime 仅 include `litenpu.h`，移除内部头/CSR/ioctl 依赖〔增补 A-19：adapter 的并发单元改为 `litenpu_context_t`——每个框架 infer-request 持一个 context，`model` 共享；禁止每次 execute 新建 `session` 或复用同一 context 并发提交〕；ET view 数组改 handle-owned/栈/线程局部固定缓冲，避免每次 execute 堆分配；按 Phase 2 线程模型减少锁定；对 pure-HW 支持路径使用现有 async/batch API；ORT `ep_partitioner.py` 与 ET `aot_partitioner.py` 统一查询 `compiler/capabilities.py` 公共规则；disabled/auto_cpu 模式下拆分 cluster 或给出明确诊断/策略，禁止静默整图 CPU；CORE_BASE Add/ReLU/Clip fusion predicate 与 compiler 一致；BO-backed/RAW quantized/INT32 透传；与 `IMP-RT` 协作基于 canonical tensor/layout 契约/pure layout primitives 融合 layout transpose + FP32 quant/dequant 到 `session_io`，减少 staging 双拷贝；不引入动态 hook/callback | adapter 薄化、共享 capability、adapter MF 修复 |
| `IMP-RT` | 提供 session_io 融合与 BO view 支持的 runtime 侧接口（遵循 canonical tensor/layout 与纯 layout primitives）；**〔Phase 6 计划新增；尚未开始/未验证：C 生成字段 helper 迁移与单一 descriptor emitter 收口〕** (a) `driver/include/internal/litenpu_hw_regs.h`、`driver/common/litenpu_plan_validator.c`/`litenpu_plan_loader*.c`/`litenpu_runtime.c`/`litenpu_diag_core.c`/`litenpu_scheduler.c`、`driver/backends/{backend_mock.c,mock_tile_exec.c}` 的 `HWTileDesc` 手写位域宏/移位/编码/解码改由 `spec/plan_contract.json` 生成常量/helper 驱动（必要兼容薄封装保留且 include-order 不变，不产生第二真源）；(b) 迁移全部 `litenpu_emit_*` 调用点至 v6 package/plan 执行：`demo/app_common/litenpu_demo_suite.c` 的合成 POST workloads 及 `test/test_v4_driver_linux_and_runner.py`/`test/test_v4_step2_driver_baremetal.py`/`test/test_v4_phase1_sched_and_multislot.py` 等（构建/测试时由 compiler 生成确定性小模型 `.pkg.bin`/C header fixture，经 `litenpu_model_load_*`（runner/context/session）执行并对独立 0-ULP golden 验证；纯 scheduler graph/fence 测试使用生成 descriptor helper/模板或 v6 fixture；保持 freestanding 无 malloc、多核/>4GB、fault-recovery、大图 ring streaming 与 0-ULP 覆盖；`demo/app_common`/测试 fixture/构建集成属本 WP，Phase 7 MF-25 仅改 `demo/baremetal/main.c` 的 batch/IO/cache 并对齐复用）；(c) 迁移验证通过后删除 `litenpu_emit_*`/描述符 params/`litenpu_ptr_ref*`/`litenpu_cmd_builder_t` 与 `driver/common/litenpu_cmd_builder_ops.c`、`driver/include/internal/litenpu_cmd_builder_internal.h`，将 `driver/common/litenpu_cmd_builder.c/.h` 收缩为 graph container/`litenpu_graph_reloc_t`/init/reset/finalize/reloc patch 基础设施（保留 weight-pack/CPU fallback 声明及既有内部 graph 消费点；public API 与 kernel UAPI 不变）；`compiler/plan_emitter.py` 为唯一 op→64B `HWTileDesc` emitter，runtime 只做 reloc 应用/`OP_SET_BASE`/`BASE_REG` 地址绑定；新增 `tools/check_layers.py` 规则禁止 `litenpu_emit_*` 定义/调用回流及生成物/批准模块外的镜像位域或双 emitter，配 synthetic 正负例测试且零新增 `tools/architecture_baseline.json` 例外 | runtime 配套改动、单一 emitter 收口与生成式字段 helper 迁移 |
| `IMP-COMP` | 完成 partitioner 所需 capability 公共 API 与一致性测试；**〔Phase 6 计划新增；尚未开始/未验证：`HWTileDesc` 位域/每 op 规则单一真源生成物〕** 扩展 `spec/plan_contract.json` 与 `tools/gen_contracts.py`：以机器可读表冻结 64B `HWTileDesc` 全 16×u32 字段/位域（`flags`/`quant_cfg`/`window_cfg`/`pad_zp_cfg`/`addr_space_cfg`/`spatial_cfg`/`tile_coord` 及 `in2_base`/`in2_stride` 各 op 双语义）与全部 `HWOpMode`/`DMAOpSubMode` 的校验、feature 需求、operand space/offset/span/align 规则（闭合、可验证的受限表达式子集），生成 Python 常量/pack-unpack/参考规则求值器与 C 内联字段编解码/规则表头（生成物带 `DO NOT EDIT`；建议独立 internal generated header 供 kernel staging；无 public API/kernel UAPI 变更，kernel 行为不在本阶段改动）；schema/生成器校验拒绝位域重叠/越界、缺失/重复 op、非法表达式/feature、未知 reserved 位；迁移 `common.py`/`compiler/plan_emitter.py`/`plan_payload.py`/`layout_normalize.py`（共享布局/span 常量部分）仅使用生成常量/helper，移除手写位域字面量与重复 packer；保持 `compiler/emulator.py` 独立（不得 import 生成器/plan/emitter 模块，仅新增只读常量 parity 测试）；`tools/gen_contracts.py --check` 与覆盖全部生成物（含既有 plan 生成物与新增 descriptor 生成物）的 tamper 反向测试、schema 正负例通过 | capability API 更新、单一真源描述符生成物与 Python/C 编解码 helper |
| `IMP-TEST` | ORT/ET host mock/partition 测试（disabled/auto_cpu/边界拆分）、adapter 并发/多 session/重复调用、真实/代理模型快速 0-ULP、copy pass/字节数/alloc 结构统计；**〔Phase 6 计划新增；尚未开始/未验证：生成契约/位域/span 与调用点迁移测试〕** Python 生成参考与 C 生成 helper/`mock_tile_exec` 编解码逐字节/逐位一致（扩展 `test_common_abi`/`test_plan_emitter_full`/`test_reloc_contract`/`test_plan_executor_serial`/`test_schema_loader_parity`），全 `HWOpMode`/`DMAOpSubMode`/flags/spatial/W4/norm 组合正向 span/feature parity 与非法字段/越界/溢出负向；生成器 `--check`/tamper 覆盖全部生成物（含既有 plan 生成物与新增 descriptor 生成物）及非法 spec 负向；迁移后源码扫描断言 `driver/`/`demo/`/`test/` 无 `litenpu_emit_*` 声明/调用残留（历史 docs/报告除外），demo/大图/fault-recovery/多核 >4GB 0-ULP 非空壳回归；新 lint 规则 synthetic 正负例通过；按测试经济性复用未变覆盖文件的 prior green 日志/hash，仅 fresh 重跑受影响测试 | 测试与结构指标、生成契约 parity 与迁移扫描测试 |
| `V-STATIC-P6` | 检查 adapter 仅 public API、无内部头/CSR/UAPI；capability/fusion predicate 与 compiler 单一来源；无重复 layout/quant 逻辑、无动态 hook/callback；诊断行为正确；无绝对路径；无 RTL 修改；**〔Phase 6 计划新增；尚未开始/未验证〕** 检查 `HWTileDesc` 位域/每 op validation/feature/span/align 规则仅有 `spec/plan_contract.json` + 生成物单一真源，全部生成物 `gen_contracts --check`/tamper 有效且覆盖完整；`common.py`/`plan_emitter.py`/`plan_payload.py`/`layout_normalize.py`/C headers/runtime/mock 无手写镜像位域或重复 packer；`litenpu_emit_*` 无剩余定义/调用、`litenpu_cmd_builder.c/.h` 仅 graph container/reloc/patch、`compiler/plan_emitter.py` 为唯一 op→descriptor emitter；本阶段无 kernel 行为/kernel UAPI/public API 改动；新增 lint 规则（禁止双 emitter/镜像位域/手写 kernel op 分支预备）活且零非 baseline 例外；`git diff --check`、无绝对路径、无 RTL 修改、无 legacy 声明 | 静态验收报告 |
| `V-SIM-P6` | 运行 adapter mock/partition/并发测试、0-ULP 快速回归、结构 copy/alloc 指标；审查 skip；禁止慢速大图 `migen.sim`；**〔Phase 6 计划新增；尚未开始/未验证〕** 运行生成契约/位域/span parity 正负例、生成器全生成物 tamper/schema 负向、迁移后 demo/test v6 package/plan 0-ULP（含多核/>4GB、fault-recovery、大图 ring streaming）、`litenpu_emit_*` 源码扫描、lint synthetic 测试及既有快速回归；区分 fresh 与 reused-with-hash（复用未变覆盖文件 prior green 日志，禁止冗余全量重跑）；审查 skip；无板级测试 | 仿真验收报告 |

**出口条件**: adapters runtime 无内部头依赖；MF-18/19/20/21 场景验证通过；无重复 layout/quant 实现；copy passes/alloc 次数下降；现有 ORT/ET 测试与 0-ULP 通过。
- **〔增补 A-09 移交自 Phase 2〕**: `compiler` / `runtime` / `partitioner` 对同一模型必须给出**相同的 capability 与 plan 判定**（单一真源 A-03 生成物，`gen_contracts --check` 绿 + 一致性测试），任一处不一致即本阶段不可 PASS。
- **〔增补 A-08〕**: copy passes / alloc 次数的降幅按 §5.7 填定的目标判定，"下降"不再单独构成通过条件。
- **〔增补 A-19〕**: ORT / ET 的并发单元为 `litenpu_context_t`（每 infer-request 一个 context、`model` 共享），多 session / 多 context 并发测试通过；adapter 内不得出现 `litenpu_session_*` 新调用点（既有调用点保留但登记）。
- **〔Phase 6 计划新增；尚未开始/未验证〕单一 `HWTileDesc` 契约与生成物**: `spec/plan_contract.json` 的字段/位域与每 op validation/feature/span/align 规则为唯一真源；`python3 tools/gen_contracts.py --check` 与覆盖全部生成物（含新增 descriptor 生成物与既有 plan 生成物）的 tamper 反向测试绿；Python/C/mock 位域/span parity 正负例与非法 spec 负向通过；无生成物/批准模块外手写位域镜像或第二套 packer；`compiler/emulator.py` 保持独立仅做只读 parity 测试；新 lint 规则活且零新增 `tools/architecture_baseline.json` 例外。
- **〔Phase 6 计划新增；尚未开始/未验证〕单一 emitter 收口**: `compiler/plan_emitter.py` 为唯一 op→64B `HWTileDesc` emitter（runtime/mock/kernel 只校验/reloc 应用/地址绑定/消费生成 helper）；`litenpu_emit_*` 定义与全部 call sites 已移除，`driver/common/litenpu_cmd_builder.c/.h` 仅保留 graph container/`litenpu_graph_reloc_t`/reloc patch 基础设施（无 public API/kernel UAPI 变化）；迁移后的 demo/测试经 v6 package/plan 0-ULP 通过（多核/>4GB/fault-recovery/大图 ring streaming 等既有覆盖保持非空壳）；新 lint 规则防止双 emitter/镜像位域回流且零新增 baseline 例外；否则本阶段不可 PASS。

---

### Phase 7 — Kernel/backend/bare-metal 软件修复（预计 2–3 周）

**目标**: 厘清 kernel/backend/bus 与 bare-metal main 的边界、同步、提交开销并修复软件 MF。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-PLAT` | 拆分 `npu_queue.c` 的 submit/wait/irq/watchdog，明确 `npu_graph.c`/`npu_mem.c`/`npu_ops.c` 职责；kernel 仅共享最小 descriptor/校验契约（当前共享 `litenpu_bo.c`/`litenpu_scheduler.c` 需显式模块化/头边界），不引入 session/runner/compiler/adapter 依赖；`bus/npu_platform.c` 与 `bus/npu_pci.c` 只做 probe/map/irq/dma/h2c-c2h/reset/cache；`backend_npu_dev.c` 明确 BO/mmap/BO_SYNC/submit/wait/IRQ（canonical `npu://` only）；**〔E-07/ADR-0009/0013〕解决 kernel 路径的 v6 plan 真实 HWTileDesc/reloc 绑定**：当前 `npu_graph.c:GRAPH_CREATE` 拒绝 `num_relocs!=0` 且拒绝 `OP_SET_BASE`/`OP_NOP_FENCE`，必须按修订 ADR-0009/0011/0013 选定并实现闭环（用户态按 BO 绑定 patch 后生成 graph，或扩展 UAPI/内核校验支持 reloc/`OP_SET_BASE` 绑定；绑定/`OP_SET_BASE` 注入属于地址绑定而非模型语义 lowering），内核仅做 UAPI 结构/BO/地址范围/feature_mask 校验；**`NPU_BATCH_SPREAD` 必须实现明确语义或移除**（当前透传但 `npu_queue.c` 无消费分支，属 no-op，不得宣称已支持；ADR-0013 决策为移除/拒绝不支持语义并保留确定性诊断，不保留 silent no-op；`LITENPU_BATCH_FLAG_GROUP_WAIT`/group fence/`wait_fence_ext` 映射按 ADR-0013/0009 冻结并测试）；kernel/user scheduler 共享策略（per-fd 配额/公平性/BO pin/取消/reset/fence/watchdog）一致性；MF-22 减少 per-step submit/wait/fence 分配、range BO_SYNC、group batch/多 step 提交（先测 IRQ/wake，不盲改 10ms fallback，对齐 SPREAD/GROUP_WAIT 语义）；MF-23 减少 per-BO ioctl/alloc/mmap/BO_SYNC、避免线性 binding 查找热路径、移除 per-batch heap alloc、减少 BO 数；MF-24 `backend_baremetal.c` range-aware D-cache/L2 维护、无 cache 时退化 fence、保持 L2>0 正确性（canonical `baremetal://` only）；MF-25 `demo/baremetal/main.c` 对齐 batch frame stride/BO 大小、清理宽泛 L2 禁用策略、POST gate 可配置、明确多 IO 范围、保留 staged fallback 与 0-ULP、无 legacy/LXSL 依赖（Phase 3 已硬删除）；**〔Phase 7 计划新增，尚未开始/未验证〕** 上述 kernel reloc/`GRAPH_CREATE`/`OP_SET_BASE` 绑定工作与 `kernel_graph_handle` 缓存保持分离且兼容：当前 `TILE`/zero-reloc 行为缓存不要求 UAPI 改动；reloc/绑定扩展须保持地址无关模板与 kernel-side 绑定校验，不得缓存/提交未经绑定校验的绝对 BO/base token；**〔Phase 7 计划新增；尚未开始/未验证：kernel 表驱动 `HWTileDesc` 校验〕** 消费 Phase 6 生成的 `HWTileDesc` 位域/op 规则/span 表：`driver/kernel/core/npu_graph.c` 的 `npu_validate_and_account_desc()` 重写为无手写 per-op `switch` 分支的通用框架（生成解码 helper 取字段→查闭合 op/submode 规则表→按生成规则计算 feature 掩码、校验谓词与各 operand span/align/space/offset/溢出→统一 `npu_account_ptr` BO/offset/range/align/feature/space/`used_space_mask` 检查），保留既有 errno/错误码语义并对损坏描述符确定性拒绝；`OP_SET_BASE`/`OP_NOP_FENCE`/reloc 结构校验复用同一生成 opcode/space/字段 helper，与本节既有 kernel reloc/`GRAPH_CREATE`/`OP_SET_BASE` 绑定工作协调且分提交；本问题本身不改变 kernel UAPI 版本/结构（既有 reloc 扩展仍按 E-07/ADR-0009 独立版本化与快照）；kernel 不依赖 compiler/runtime/runner/adapter，RV32 freestanding 无 64 位除 helper；H1/H2/H3 仅更新 spec/生成表（`Hn-DR` 仍冻结当前代 descriptor 位域/编码）并重生成，不得手改 kernel op 分支/镜像位域 | kernel/backend/bus/bare-metal 修复、reloc/`GRAPH_CREATE`/`OP_SET_BASE` 绑定、`NPU_BATCH_SPREAD` 实现或移除、契约测试、kernel 表驱动 `HWTileDesc` 校验 |
| `IMP-RT` | **〔Phase 7 计划新增；尚未开始/未验证，独立 `V-STATIC-P7`/`V-SIM-P7` 未运行〕kernel graph handle 生命周期修复与 `kernel_graph_handle` 缓存**（研究证据见 `build/refactor/P7/KERNEL_GRAPH_CACHE/report.md`）：修复每 inference/每 HW segment/每 batch item 重复 kernel `GRAPH_CREATE`、descriptor 复制/kernel 重复校验与 graph handle 泄漏（当前同步栈局部 `litenpu_cmd_graph_t` 丢失 handle、异步 `prepare_async` 清零 handle、runner/session/context destroy 无 `GRAPH_DESTROY`）；对不可变 pure-HW 单段 graph 在 runner/context 内缓存 `kernel_graph_handle`，同步多段/async/batch 按 segment 建缓存项，key 覆盖 descriptor 字节/CRC32、`num_descs`、`required_features`（及 segment 模板 offset/size 等必要身份），仅 key 匹配时复用，否则经释放 helper 释放旧 handle 后重建；新增 scheduler 释放 helper `litenpu_sched_kernel_graph_release`（经 kernel `graph_destroy` 销毁并原子清零 handle，空 handle no-op；同时支持 runner/segment cache handle 释放）；`litenpu_cmd_graph_init`/`init_bo`/`reset` 改为 handle-aware（重填/重置前要求或执行显式释放，不静默丢弃非零 handle）；runner/session/context destroy 在 async drain 后释放全部缓存 handle 并清零，覆盖同步/异步/多段/batch/重复运行/context 创建销毁/部分初始化/失败展开路径；确保同 fd handle ID 复用（kernel idr 复用）不命中陈旧缓存、stale descriptor mutation/缓存 key 变化使旧 handle 失效、设备 close/unbind/reset/reopen 后 handle 清零不复用；保持当前 `TILE`/zero-reloc 行为且缓存不要求 UAPI 改动，与 IMP-PLAT 的 kernel v6 reloc/`OP_SET_BASE` 绑定工作保持独立且兼容（若产生地址相关 descriptor/BO token 不得无绑定校验缓存）；记录/暴露 `GRAPH_CREATE`/`GRAPH_DESTROY`/descriptor copy/validate/ioctl 计数指标 | kernel graph handle 生命周期修复与缓存、释放 helper、指标 |
| `IMP-ARCH` | 更新 kernel UAPI 快照、单版本/干净拒绝契约矩阵、bus ops 契约与 `doc/COMPATIBILITY.md` 条目；明确用户/内核头一致性与 32/64 位布局断言；确认无 legacy/旧版本兼容接受承诺语言（clean-build E-09）；**〔E-07〕配合修订 ADR-0009/0013 冻结 kernel reloc/`GRAPH_CREATE`/`OP_SET_BASE` 地址绑定与 `NPU_BATCH_SPREAD`/`GROUP_WAIT` 语义，并同步权威文档**；**〔Phase 7 计划新增，尚未开始〕** 若 IMP-PLAT reloc/绑定扩展新增 graph UAPI 元数据，更新 UAPI/布局快照并保证与缓存 key/绑定校验一致；当前 `TILE`/zero-reloc 缓存修复不要求 UAPI 版本/布局变更；**〔Phase 7 计划新增；尚未开始〕** 同步文档与契约说明：kernel 校验采用 Phase 6 生成表驱动、无手写 per-op 分支/镜像位域；H1-H3 的 `HWTileDesc` bitfield/span/feature 规则唯一真源为 `spec/plan_contract.json` + 生成物（`Hn-DR` 冻结当前代位域）；确认本问题不改变 UAPI 快照，若与既有 kernel reloc 扩展合并则单列版本化快照变更与理由，无旧兼容声明 | UAPI/兼容文档 |
| `IMP-TEST` | 扩展 `litenpu_diag`/phase counters；host kernel harness、PCIe mock、range-sync/cache maintenance 测试；RV32 freestanding 编译检查；目标用户态构建检查；**〔E-07/ADR-0013〕kernel reloc/`GRAPH_CREATE`/`OP_SET_BASE` 绑定 0-ULP、非法 reloc/opcode/BO range 负向测试、`NPU_BATCH_SPREAD` 实现/移除负向与语义测试、kernel/user scheduler 策略一致性测试（与 Phase 5 `test_runtime_scheduler.py` 对齐），并覆盖 Phase 5 调度器/驻留/BO pin 测试在 kernel 路径的映射**；**〔Phase 7 计划新增；尚未开始/未验证〕** graph handle 生命周期/缓存测试与指标：按每次运行断言 `GRAPH_CREATE`/`GRAPH_DESTROY` 计数与 descriptor 复制/校验/ioctl 削减（host fake kernel backend + kernel harness），pure 单段重复同步/异步/batch 运行 warmup 后每 runner 共 1 次 `GRAPH_CREATE` 且后续 0 次重建、hybrid 多段按唯一 segment 各 1 次且重复运行不增长，runner/session/context destroy 后释放全部 handle 且 fd close 前无 live graph；async/重复/batch/context destroy/部分初始化/失败展开无泄漏；覆盖同 fd handle 复用、stale descriptor mutation、缓存 key 变化/失效、设备 close/reset/double destroy 负向测试，以及 kernel/user 生命周期/绑定一致性（同 handle 多绑定提交、非法/过小 BO 拒绝、fd close 释放）；mock/baremetal 路径 0-ULP 不回归；为板级 cache/L2/IRQ/DMA 项准备硬件验收脚本/清单；**〔Phase 7 计划新增；尚未开始/未验证：kernel 表驱动校验正负矩阵〕** 扩展 `test/test_v4_kernel_graph_and_uapi.py` host kernel harness：覆盖全 `HWOpMode`/`DMAOpSubMode`/flags/spatial/W4 group/norm/fused-LUT/asym-zp/per-channel/accum-out 的 Python 生成参考 vs C 生成表 vs kernel 校验 vs `mock_tile_exec` span/feature/used_space 正向 parity，以及损坏描述符/未知 opcode/op_mode/submode/dtype、长度/步长/对齐/溢出、`c_blks` 越界、feature 缺失、RAW/ONCHIP/非法 space、范围越界、malformed `OP_SET_BASE`/`NOP_FENCE`/reloc/BO range/align 负向确定性拒绝；ASAN/UBSAN dma16/dma64/non-pow2-dma12、RV32 无 `__udivdi3`/`__umoddi3` 检查；复用 Phase 6 已验证生成物与未变路径 prior green 证据，仅 fresh 重跑受影响测试；确保 mock/baremetal/0-ULP 不回归且无 skip 伪装 PASS | 测试、诊断与硬件验收准备、kernel 表驱动校验正负矩阵 |
| `V-STATIC-P7` | 检查 kernel core/bus/backend 边界与 UAPI 版本/布局；kernel 不依赖用户态 runtime/compiler/adapters；核验 MF-22/23/24/25 逻辑与错误处理；检查 `npu_graph.c` descriptor/BO/地址范围校验；**〔E-07〕检查 kernel reloc/`GRAPH_CREATE`/`OP_SET_BASE` 绑定方案闭环、`NPU_BATCH_SPREAD` 已实现确定语义或已移除（无 no-op 宣称）、kernel/user scheduler 策略一致**；**〔Phase 7 计划新增；独立 `V-STATIC-P7` 尚未运行，实现未开始〕** 检查 graph handle 生命周期/缓存契约：`litenpu_sched_kernel_graph_release` 经 kernel `graph_destroy` 销毁并清零 handle、空 handle no-op；`cmd_graph_init`/`init_bo`/`reset` handle-aware；runner/segment 缓存 key 覆盖 descriptor 字节/CRC/`num_descs`/`required_features`；runner/session/context destroy/async drain/failure/partial-init 释放全部 handle；无未校验绑定即缓存绝对 BO/base token 的路径；`TILE`/zero-reloc 缓存不要求 UAPI 改动且与 reloc/`OP_SET_BASE` 绑定兼容；检查 RTL/Tile/CommandRing/CSR 无修改（ADR-0014 H1-H3 尚未开始）；检查无绝对路径、无 legacy 引用；未实现/未运行不得宣称 PASS；**〔Phase 7 计划新增；尚未开始/未验证〕** 检查 kernel `npu_graph.c` 由 Phase 6 生成 bitfield/op-rule/span 表驱动、无手写 per-op `switch` 分支/镜像位域；`gen_contracts --check`/tamper 与 Python/C/mock bitfield/span parity 证据有效；kernel 无 compiler/runtime/runner/adapter 依赖、RV32 无 64 位除 helper；本问题无 kernel UAPI 快照变化（或与既有 reloc 版本化变更单列一致）；新增 lint 规则（禁止 kernel 手写 op 分支/手写镜像位域、禁止双 emitter/镜像位域回流）活且零新增 baseline 例外；复用未变覆盖文件 prior green 证据（hash 登记），不得以未运行冒充 PASS | 静态验收报告 |
| `V-SIM-P7` | 运行 host kernel/backend contract 测试、range-sync/cache 单测、RV32 bare-metal 编译、Linux 用户态库与目标构建检查、既有快速 0-ULP；**〔E-07〕kernel reloc/`GRAPH_CREATE`/`OP_SET_BASE` 绑定与非法输入负向测试、`NPU_BATCH_SPREAD` 语义/移除验证、kernel/user scheduler 一致性测试**；**〔Phase 7 计划新增；独立 `V-SIM-P7` 尚未运行，实现未开始〕** 运行 graph handle 生命周期/缓存计数、descriptor 复制/校验/ioctl 削减指标、kernel/user 一致性及负向/stale/key/handle 复用/close/reset/失败路径测试，提供可缓存路径 repeated run 无 per-run `GRAPH_CREATE`、destroy 释放全部 handle、无泄漏/UAF/handle 复用问题的证据；必要时单样本定向 xsim；板级 cache/L2/IRQ/DMA 项明确列入最终硬件验收覆盖；审查 skip；禁止慢速大图 `migen.sim`；**〔Phase 7 计划新增；尚未开始/未验证〕** 运行 kernel 表驱动校验正负矩阵（全 op/submode/flag 正向 span/feature parity；malformed/range/align/feature/space/reloc/BO 负向确定性拒绝，含 ASAN/UBSAN dma16/dma64/non-pow2-dma12）、生成物 `--check`/tamper 与 Python/C/mock parity、RV32 无 `__udivdi3`/`__umoddi3` 检查、mock/baremetal 0-ULP 回归；复用 Phase 6 已覆盖生成物与未变路径 prior green 日志（hash 登记），仅 fresh 重跑受影响测试；无板级测试 | 仿真验收报告 |

**出口条件**: kernel core/bus/backend 边界清晰；MF-22/23/24/25 主机与结构测试通过；Linux 用户态、bare-metal、目标构建不回归；板级相关项已列入最终硬件验收清单并可由生产路径验证。
- **〔增补 A-08〕**: MF-22/23/24/25 的 per-step submit/wait、BO 数、ioctl 数、BO_SYNC 次数四项必须对照 §5.7 的填定目标判定（基线来自 P0 baseline 与 `litenpu_diag`）；未填目标或未达成即不可 PASS。
- **〔E-07/ADR-0009/0013 新增〕**: kernel 路径 reloc/`GRAPH_CREATE`/`OP_SET_BASE` 地址绑定闭环已实现并通过 0-ULP/负向测试（不得假设 v6 `lp_reloc_t` 可直接进入当前接受 only-TILE/zero-reloc 的 `GRAPH_CREATE`）；`NPU_BATCH_SPREAD` 已实现明确语义或移除（no-op 不得发布）；kernel/user scheduler 策略、BO pin、取消/reset、group fence/`GROUP_WAIT` 映射一致性测试通过；本阶段仍无 RTL 修改，H1-H3 在 Phase H1-H3 单独授权执行。
- **〔Phase 7 计划新增：kernel graph handle 生命周期/缓存契约；尚未开始/未验证，独立 `V-STATIC-P7`/`V-SIM-P7` 未运行〕**: 修复每 inference/每段重复 kernel `GRAPH_CREATE`/descriptor 复制/重复校验与 graph handle 泄漏；pure-HW 单段缓存 `kernel_graph_handle` 于 runner/context，同步多段/async/batch 按 segment 以 descriptor 字节/CRC/`num_descs`/`required_features` 为 key 缓存；释放 helper `litenpu_sched_kernel_graph_release` 经 kernel `graph_destroy` 销毁并清零 handle，`cmd_graph_init`/`init_bo`/`reset` handle-aware，runner/session/context destroy（async drain 后）及失败/部分初始化路径释放全部 handle 并清零；覆盖同 fd handle 复用、stale descriptor mutation、设备 close/reset/double destroy 安全；保持当前 `TILE`/zero-reloc 行为且不要求 UAPI 改动，并与既有 kernel reloc/`OP_SET_BASE` 绑定工作兼容（无未校验绑定的绝对 BO/base token 缓存）；须提供 kernel/user 一致性、可缓存路径无 per-run `GRAPH_CREATE`、destroy 全部释放、无泄漏/UAF/handle 复用问题的生命周期/计数/削减指标/负向测试证据，否则本阶段不可 PASS。
- **〔Phase 7 计划新增；尚未开始/未验证：kernel 表驱动 `HWTileDesc` 校验〕**: Phase 6 生成的 `HWTileDesc` 位域/op 规则/span 表已接入 `driver/kernel/core/npu_graph.c`，`npu_validate_and_account_desc()` 为无手写 per-op 分支的通用表驱动框架（字段解码→规则校验/feature/span/align/space/offset→BO range/`used_space_mask` 记账），覆盖全 op/submode/flag 正向 span/feature parity 与 malformed/range/align/feature/space/reloc/BO 负向确定性拒绝；Python/C/kernel/mock bitfield/span parity、`gen_contracts --check`/全生成物 tamper 与非法 spec 负向全绿；kernel 不依赖用户态 runtime/compiler/adapter，RV32 无 64 位除 helper；本问题不要求也未发生 kernel UAPI 变更（与既有 kernel reloc 扩展分离/版本化）；新 lint 规则活且零新增 baseline 例外；H1/H2/H3 仅经 spec+regen 演进 descriptor 位域/span，否则本阶段不可 PASS。

---

### Phase H1 — Minimal RTL Enabler: HW-1 Partial-Word/Byte-Masked DMA2D + Output Packer（〔E-08/ADR-0014；E-09 clean-build〕，Phase 7 后、Phase 8 前）

**目标**: 按 `doc/adr/0014-minimal-rtl-enabler-program.md` §2 HW-1 实现有限 RTL 使能器：DMA2D byte-masked/partial-word Copy/Write/Concat/Transpose + masked/unmasked output packer，消除 32B DMA / `SWAP_MID` / YOLO `CONCAT` / 非对齐 N-tail 输出的 CPU fallback、hybrid `compact_rows` 与额外 segment/sync/submission。仅授权 ADR-0014 指定表面；**不做**多引擎/多队列/step barrier/异步调度器/跨 tile 双缓冲 RTL。**E-09 clean-build**：不要求旧 bitstream/旧 package 兼容、旧编码 fallback 或保留旧 RTL/descriptor 行为；H1-DR 可冻结/分配当前代 64B `HWTileDesc` 位/编码（不保留旧 reserved-bit 语义），仍保持当前 HW ABI v3 单 in-order CommandRing/TileEngine/互斥 mux 语义。

**前置门禁（RTL 编辑前必须完成）**:
1. Phase 7 出口全绿（软件栈稳定，H1 不前置 Phase 3B/4/5/7，但其软件侧能力门控/确定性诊断或显式 CPU fallback 路径已就绪；无旧编码 fallback）。
2. **H1-DR 设计评审/能力冻结**：记录当前代 H1 能力位（建议 `HWFeature.DMA_PARTIAL_WORD = 0x10`；确切名称/位值/预设组合在 `spec/capability_geometry.json` 冻结并由 `tools/gen_contracts.py` 重新生成/校验；当前树 `CNN`/`SEQ_TF`/`VIT`/`FULL` 预设可保留或由 H1-DR 在 spec 中显式扩展/调整，不承诺旧 preset/旧 bitstream 行为保持）、当前代 `HWTileDesc` 64B（16×u32）位/编码分配或版本化能力方案（H1-DR 明确冻结，可变更当前代位域但不保留旧 reserved-bit 语义；仍保持当前 ABI v3 单 in-order CommandRing/TileEngine/互斥 mux 字段语义）、目标模块/文件清单（ADR-0014 §2 HW-1）、错误码/能力缺失确定性诊断或显式 CPU fallback（无旧编码 fallback）、§5.7 数值目标；`python3 tools/gen_contracts.py --check` + tamper 反向测试通过。
3. 基线记录：H1 前当前树的 32B-DMA `SWAP_MID`/`CONCAT`/非对齐 N-tail fallback/hybrid 计数、steps/submissions/syncs 与 0-ULP 基线；当前 feature 启用正向 + 能力缺失/bitstream-package 不匹配确定性拒绝测试计划冻结（无旧 bitstream/旧 package 兼容测试）。

> **〔Phase 6/7 计划新增说明；尚未开始/未验证，适用于 H1/H2/H3〕**: Phase 6/7 完成后，`HWTileDesc` bitfield/span/feature 规则唯一定义于 `spec/plan_contract.json` 并由 `tools/gen_contracts.py` 生成 Python/C/kernel 表（`--check`/全生成物 tamper 反向测试守护）；`compiler/plan_emitter.py` 为唯一 op→64B `HWTileDesc` emitter，`driver/common/litenpu_cmd_builder.c/.h` 仅保留 graph container/`litenpu_graph_reloc_t`/reloc patch 基础设施，kernel `driver/kernel/core/npu_graph.c` 由生成表驱动（无手写 per-op 分支/镜像位域）。H1/H2/H3 的 `Hn-DR` 仍负责在任何 RTL 编辑前冻结当前代 64B `HWTileDesc` 位域/编码映射（可变更/分配当前代位域但不得保留旧 reserved-bit 语义）；其能力位/描述符位/feature/span 规则变更必须更新 spec 并重新生成 Python/C/kernel 生成物，不得新增手写镜像位域、runtime/mock/kernel per-op 分支或第二 emitter；tamper/parity/负向测试与 Hn 出口门禁沿用 Phase 6/7 要求。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-RTL` | 按 ADR-0014 §2 HW-1 修改授权表面：`frontend/dma.py` 部分字/字节掩码/strobe 或 RMW 安全读写（`_Strided2DController`/`TensorDMANative`/`TensorDMAWishbone`/`TensorDMAAXI`，cacheline/边界安全）；`core/subengine.py` DMA 命令/流 mux 的文档化 byte-enable/valid-mask 字段（保持互斥 mux）；`core/dma_ops.py` COPY_2D/FILL_CONST/GATHER_ROWS 部分字/非对齐行；`core/transpose.py` SWAP_MID/TRANSPOSE_2D 部分行或字节掩码路径；`core/buffers.py` `OutputWordPacker` masked/unmasked lane/last-beat 打包；`core/engine.py` 配置锁存/写 drain/错误语义与 `core/csr_defs.py` 能力报告/当前代描述符位分配；`soc/integration.py` 仅在 H1-DR 明确清单内最小接线；保持 CommandRing/TileEngine 单核顺序语义不变 | H1 RTL 独立提交（按 H1-DR 冻结的当前代能力位/描述符映射；缺位确定性诊断/显式 CPU fallback，无旧编码 fallback） |
| `IMP-COMP` | H1 能力谓词/预算/诊断：`compiler/geometry.py`/`capabilities.py`/`diagnostics.py`/`lowering.py`/`lowering_passes.py` 支持部分字 `CONCAT`/`SLICE`/`PAD`/`SWAP_MID`/非对齐 N-tail 输出规划（仅在目标 `feature_mask` 含 H1 位时发射当前代新语义；否则确定性 compile/load 诊断或显式 CPU fallback，`--strict-hw` 不静默降级，无旧编码 fallback）；输出逻辑/有效行/N-K/raw padded 指标；真实 64B `HWTileDesc` 模板 + `lp_reloc_t`（32-bit 偏移/space 绑定）与 `hw_geometry`；H1 缺失/不匹配/启用正向诊断 | H1 compiler 规划/描述符/诊断与测试 |
| `IMP-RT` | H1 plan/descriptor 校验与执行支持：`driver/common/litenpu_plan_validator.c`/`litenpu_plan*.c`、`driver/include/internal/litenpu_plan.h`/`litenpu_reloc.h` 支持当前代 H1 字段/位与 `required_features`/`hw_geometry` 当前构建配对校验（缺失/不匹配确定性 `LITENPU_ERR_HW_CAPS_MISMATCH`/H1-DR 冻结错误码）；`litenpu_cmd_builder.c`/`litenpu_runner.c`/`litenpu_cpu_fallback.c` 真实 HWTileDesc 发射/patch（`OP_SET_BASE`/`BASE_REG` 地址绑定）与确定性拒绝/诊断或显式 CPU fallback（无旧编码 fallback）；`backend_mock.c`/`mock_tile_exec.c` 真实 64B HWTileDesc CommandRing 路径 parity；`common.py`/`litenpu_hw_regs.h` 按 spec 生成/镜像（无第二真源） | H1 runtime/plan/descriptor、mock 路径与能力门控/诊断 |
| `IMP-TEST` | H1 定向单测/属性/负向：字节掩码/部分字/RMW/非对齐行/最后一 beat/last-tail、32B/64B/128B/256B DMA 矩阵、cacheline/onchip 边界、`SWAP_MID`/`CONCAT`/N-tail 0-ULP（独立 numpy oracle + golden，不改已冻结期望值除非显式 re-freeze PR）；真实 HWTileDesc 模板逐字节/reloc 地址无关性；C mock backend/CommandRing 0-ULP；当前 clean-build bitstream↔package 配对正向（feature 启用）+ 能力缺失/不匹配确定性拒绝负向（package 要求 H1 而 bitstream 无位 → `LITENPU_ERR_HW_CAPS_MISMATCH`/H1-DR 冻结错误码；无旧编码 fallback；无旧 bitstream/旧 package 兼容测试）；单样本定向 `xsim` 边界用例与 §5.7 指标采集 | H1 测试套件、xsim 证据、0-ULP/指标报告 |
| `V-STATIC-H1` | 只读静态验收：确认仅 ADR-0014 §2 HW-1 授权文件/表面改动、当前代能力位/描述符 H1-DR 冻结与 spec 单一真源（无旧 reserved-bit/旧 bitstream 行为保持要求）、`gen_contracts --check`/tamper 绿、compiler 能力门控/确定性诊断/显式 CPU fallback（无旧编码 fallback）、runtime 无语义 lowering/无第二真源、无多引擎/异步调度器 RTL、无假重叠宣称、无板卡/静态/legacy 范围外改动、无绝对路径、测试非空壳、`git diff --check` | H1 静态验收报告 |
| `V-SIM-H1` | 只读仿真验收：运行 H1 host/mock/emulator 0-ULP、当前能力启用正向 + 能力缺失/不匹配确定性拒绝负向测试（无旧 bitstream/旧 package 兼容测试）、真实 HWTileDesc C mock backend/CommandRing 0-ULP、由 Vivado 执行的**单样本定向 `xsim`**（工具缺失记录 `INCOMPLETE`/`BLOCKED` 不得 PASS）、§5.7 基线→实测→目标对比；审查 skip；禁止慢速大图 `migen.sim`；**无板级测试** | H1 仿真/0-ULP/xsim 验收报告 |

**出口条件**: H1-DR 能力/描述符冻结记录存在且 RTL 编辑前已完成；`gen_contracts.py --check` 绿；H1 授权表面实现当前代能力门控：当前 feature 启用路径 0-ULP（当前 bitstream↔当前 package 配对，`feature_mask`/`required_features`/`hw_geometry`）；能力缺失/不匹配确定性拒绝负向通过（无旧编码 fallback；无旧 bitstream/旧 package 兼容测试）；H1 能力位下 32B DMA `SWAP_MID`/`CONCAT`/非对齐 N-tail 路径 0-ULP（host/emulator/C mock backend/CommandRing）+ 单样本定向 `xsim` 通过；`test_reloc_contract`/真实 HWTileDesc/reloc/BASE_REG 测试通过；§5.7 目标阶段前填定并报告（未达成按缺陷路由，不静默豁免）；H1 独立提交可回滚（回滚 = revert 当前树对应提交并 clean rebuild；不承诺旧 bitstream/旧 package 仍可运行）；**无板级测试（Phase 8 `V-HW-FINAL` 再验证生产路径）**。

---

### Phase H2 — Minimal RTL Enabler: HW-2 Tail Masks, Small-M/Adaptive Tile, W4 Weight Reuse/Group Overhead（〔E-08/ADR-0014；E-09 clean-build〕，H1 后、Phase 8 前）

**目标**: 按 ADR-0014 §2 HW-2 实现 N/K/M tail masks、small-M/adaptive tile、W4 weight reuse/group overhead 改进（MF-09/10/12），减少 padding 膨胀与 W4 权重/header reload 开销，并修正 padded-op 统计口径（逻辑/有效行/N-K/raw ONNX）。**不做** MF-04（`group_size < tile_k`）或通用多引擎/异步调度器 RTL；保持单 `TileEngine` 顺序描述符语义与当前 HW ABI v3 单 in-order CommandRing/TileEngine/互斥 mux 执行语义。**E-09 clean-build**：不要求旧 bitstream/旧 package 兼容、旧编码 fallback 或保留旧 RTL/descriptor 行为；H2-DR 可冻结/分配当前代 64B `HWTileDesc` 位/编码与 W4 header/group 格式（不保留旧 reserved-bit 语义/旧 bitstream 行为）。

**前置门禁（RTL 编辑前必须完成）**:
1. Phase 7 与 H1 出口全绿（H2 顺序在 H1 后，避免描述符位/字节掩码冲突；若 H1 未落则 H2 不得启动）。
2. **H2-DR 设计评审/能力冻结**：记录当前代 H2 能力位（建议 `HWFeature.TILE_TAIL_MASK = 0x20`；确切名称/位值/预设组合/是否细分在 spec 冻结）、完整当前代 64B `HWTileDesc` 位/编码冻结表（tail masks/adaptive tile/W4 reuse 所需字段，由 H2-DR 明确分配/变更当前代位域或采用 ADR 修订的版本化方案，不保留旧 reserved-bit 语义/旧 bitstream 行为；保持当前 ABI v3 单 in-order CommandRing/TileEngine/互斥 mux 字段语义）、当前代 W4 header/group 格式与 C packer parity 规则、目标模块清单、错误码/能力缺失确定性诊断或显式 CPU fallback（无旧编码 fallback）、§5.7 目标；`gen_contracts.py --check` + tamper 通过；当前树行为基线 + 当前 feature 启用正向/能力缺失或不匹配拒绝测试计划（无旧 bitstream/旧 package 兼容要求）。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-RTL` | 按 ADR-0014 §2 HW-2 修改授权表面：`core/pe.py`/`core/accum.py`/`core/epilogue.py` M/N/K tail masks/有效 lane 门控（保持有效元素 bit-exact）；`core/spatial2d.py` partial `c_in`/tail 掩码；`core/unpack.py`/`core/buffers.py` W4 group header/scale 处理与跨顺序 M-tile 权重复用（如 H2-DR 冻结该方案，仍在单 descriptor/单引擎顺序模型内）；`core/engine.py` 锁存/执行 new descriptor 字段、small-M/adaptive tile/W4 reuse 流程、当前代能力/描述符位分配；`core/csr_defs.py` feature_mask/当前代描述符位；`common.py`/`litenpu_hw_regs.h` 按 spec 镜像，不新增 CSR 地址除非另有 ADR | H2 RTL 独立提交（按 H2-DR 冻结的当前代能力/描述符映射；缺位确定性诊断/显式 CPU fallback，无旧编码 fallback） |
| `IMP-COMP` | H2 planner/diagnostics/指标修正：`lowering.py`/`lowering_passes.py`/`packer.py`/`geometry.py`/`capabilities.py`/`diagnostics.py` 在含 H2 位目标上发射 tail/small-M/W4 reuse 当前代真实 HWTileDesc 模板与 reloc；缺位时确定性 compile/load 诊断或显式 CPU fallback（无旧编码 fallback）；padded-op 分逻辑/有效行/N-K/raw ONNX，修复 MF-09/10 指标失真；保持 MF-04 不在范围；`--strict-hw` 无静默降级 | H2 compiler 能力门控/描述符/诊断与指标 |
| `IMP-RT` | H2 plan/descriptor/打包/运行支持：`litenpu_plan_validator.c`/`litenpu_plan*.c` 校验当前代 H2 位/字段/`required_features`/`hw_geometry` 与确定性拒绝（不匹配 `LITENPU_ERR_HW_CAPS_MISMATCH` 等）；`litenpu_cmd_builder.c`/`litenpu_runner.c`/`litenpu_weight_pack.c`/`litenpu_cpu_fallback.c` 支持真实 HWTileDesc patch/`OP_SET_BASE`/`BASE_REG` 绑定与确定性诊断/显式 CPU fallback（无旧编码 fallback）；W4 C packer 与 compiler 规则 parity（MF-26）；`backend_mock.c`/`mock_tile_exec.c` 真实 HWTileDesc CommandRing 0-ULP；`common.py`/headers 单一真源 | H2 runtime/plan/descriptor/W4 parity 与 mock 路径 |
| `IMP-TEST` | H2 定向单测/属性/负向：M/N/K tails（奇 size、small-M M=1/7/19/50、窄 conv、有效 lane 0-ULP）、adaptive tile/small-M 选择、W4 group_size 16/32/64/128/header/weight-reuse 0-ULP 与字节计数、当前 feature 启用正向（当前 bitstream↔当前 package 配对）+ 能力缺失/不匹配确定性拒绝负向（无旧编码 fallback；无旧 bitstream/旧 package 兼容测试）、指标口径测试（逻辑/有效行/N-K/raw）、真实 HWTileDesc/C mock backend/CommandRing 0-ULP、单样本定向 `xsim` 与 §5.7 指标采集 | H2 测试套件、xsim 证据、0-ULP/指标报告 |
| `V-STATIC-H2` | 只读静态验收：仅 ADR-0014 §2 HW-2 授权范围；当前代 64B HWTileDesc/能力 H2-DR 冻结与 spec 单一真源（`gen_contracts --check`/tamper；无旧 reserved-bit/旧 bitstream 行为保持要求）；compiler/runtime 能力门控/确定性诊断/显式 CPU fallback（无旧编码 fallback）；W4 packer parity；无 MF-04/多引擎/异步调度器/假重叠；无板卡/范围外改动、无绝对路径、测试非空壳、`git diff --check` | H2 静态验收报告 |
| `V-SIM-H2` | 只读仿真验收：H2 host/mock/emulator 0-ULP、tail/small-M/W4 矩阵、当前能力启用正向/缺失或不匹配确定性拒绝负向、真实 HWTileDesc C mock backend/CommandRing 0-ULP、Vivado 单样本定向 `xsim`（缺失记录 `INCOMPLETE`/`BLOCKED` 不得 PASS）、§5.7 基线→实测→目标对比；审查 skip；禁止慢速大图 `migen.sim`；**无板级测试** | H2 仿真/0-ULP/xsim 验收报告 |

**出口条件**: H2-DR 冻结记录存在；`gen_contracts.py --check` 绿；H2 能力位下 tail/small-M/W4 reuse 路径 0-ULP（含 W4 group/header/小 M 用例）并保持有效元素精确；当前 clean-build bitstream↔package 配对正向通过（`feature_mask`/`required_features`/`hw_geometry`）；能力缺失/不匹配确定性拒绝负向通过（无旧编码 fallback；无旧 bitstream/旧 package 兼容测试）；真实 HWTileDesc C mock backend/CommandRing 0-ULP + 单样本定向 `xsim` 通过；padded-op 指标口径修复并验证；§5.7 阶段前填定目标达标报告；H2 独立提交可回滚（回滚 = revert 当前树对应提交并 clean rebuild；不承诺旧 bitstream/旧 package 仍可运行）；**无板级测试**。

---

### Phase H3 — Minimal RTL Enabler: HW-3 NormReduceEngine Pipelining/Vectorization/Internal Overlap（〔E-08/ADR-0014；E-09 clean-build〕，H2 后、Phase 8 前）

**目标**: 按 ADR-0014 §2 HW-3 优化 `core/norm_reduce.py` `NormReduceEngine`（multi-row pipeline/vectorized/fused reduction、pipelined/LUT reciprocal/divider/isqrt、descriptor 内 DMA/compute overlap、emit bubble 削减），降低 transformer Norm/Softmax 模拟周期；严格保持 0-ULP 整数舍入、量化 clamp/ZP、`c_valid`/`max_c_valid` 与 `NORM_AUX_CAUSAL_ROW_INC` causal 语义，行宽 ≤ `max_row_bytes`（4096）。**不做**跨 descriptor/step/tile 重叠或多引擎/异步调度器 RTL。**E-09 clean-build**：不要求旧 bitstream/旧 package 兼容、旧编码 fallback 或保留旧 RTL/descriptor 行为；H3-DR 可冻结/分配当前代 descriptor/flag 位或版本化编码（不保留旧 reserved-bit 语义/旧 bitstream 行为），仍保持当前 `HWOpMode` 枚举与 HW ABI v3 单 in-order CommandRing/TileEngine/互斥 mux 语义。

**前置门禁（RTL 编辑前必须完成）**:
1. Phase 7 与 H2 出口全绿（H3 顺序在 H2 后；若前相未完成不得启动）。
2. **H3-DR 设计评审/能力冻结**：记录当前代 H3 能力位（建议 `HWFeature.NORM_PIPELINE = 0x40`；确切名称/位值/预设组合在 spec 冻结）、是否需要/如何分配当前代 descriptor/flag 位或版本化编码（由 H3-DR 明确冻结，可变更当前代位域但不保留旧 reserved-bit 语义/旧 bitstream 行为；若无新位则冻结现有 `window_cfg`/`spatial_cfg`/`HWOpMode` 当前语义并加能力门控，保持当前 `HWOpMode` 枚举与 ABI v3 单 in-order CommandRing/TileEngine/互斥 mux 执行语义）、`spec/`+`tools/gen_contracts.py` 更新、目标模块清单、精确 0-ULP 参考向量（含 causal `ROW_SOFTMAX`、`c_valid<row_bytes`、INT8/UINT8、ZP/clamp）、§5.7 目标与 xsim 测量方法；当前树行为基线 + 当前 feature 启用正向/能力缺失或不匹配拒绝测试计划（无旧 bitstream/旧 package 兼容要求）。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-RTL` | 按 ADR-0014 §2 HW-3 修改 `core/norm_reduce.py`（multi-row pipeline/vectorized/fused passes/pipelined 或 LUT 精确整数除法/平方根/emit 优化/descriptor 内 DMA-compute overlap），`core/engine.py` 参数锁存/start/done/error/与共享 `OutputWordPacker` 集成；`core/subengine.py`/`core/buffers.py` 仅在 H3-DR 冻结清单内最小改动（不新增并发 mux client）；`common.py`/`core/csr_defs.py` 当前代能力位/描述符位；保持当前 `HWOpMode`/causal/量化语义与 ABI v3 单 in-order CommandRing/TileEngine/互斥 mux 执行语义（不保留旧 bitstream 行为） | H3 RTL 独立提交（按 H3-DR 冻结的当前代能力/描述符映射；缺位确定性诊断/显式 CPU fallback，无旧编码 fallback） |
| `IMP-COMP` | H3 仅 capability gating/descriptor/plan 元数据与诊断：`capabilities.py`/`geometry.py`/`lowering.py`/`lowering_passes.py`/`plan_builder.py`/`diagnostics.py` 不改变 Norm/Softmax 数学语义；仅在目标含 H3 位时选择当前代新 descriptor/参数编码，否则确定性 compile/load 诊断或显式 CPU fallback（无旧编码 fallback）；真实 HWTileDesc 模板/reloc/预算更新（若需要） | H3 compiler 能力门禁/元数据与诊断 |
| `IMP-RT` | H3 plan/descriptor/能力校验与 fallback：`litenpu_plan_validator.c`/`litenpu_plan*.c`/`litenpu_cmd_builder.c`/`litenpu_runner.c`/`litenpu_cpu_fallback.c` 支持当前代 H3 位/字段/`required_features`/`hw_geometry` 校验、缺位或不匹配确定性拒绝/诊断或显式 CPU fallback（无旧编码 fallback）、真实 HWTileDesc patch/绑定；`backend_mock.c`/`mock_tile_exec.c` 与 `compiler/emulator.py` 语义 parity（保持 oracle 独立） | H3 runtime/plan/descriptor、mock/emulator parity |
| `IMP-TEST` | H3 定向 0-ULP/性能测试：非 causal `LAYERNORM`/`RMSNORM`/`ROW_SOFTMAX`、causal `NORM_AUX_CAUSAL_ROW_INC`（含 `c_valid`/`max_c_valid` 递增）、行宽边界 ≤4096、INT8/UINT8、ZP/clamp、奇数列/多行、重复运行 0-ULP；当前 feature 启用正向（当前 bitstream↔当前 package 配对）+ 能力缺失/不匹配确定性拒绝负向（无旧编码 fallback；无旧 bitstream/旧 package 兼容测试）；真实 HWTileDesc C mock backend/CommandRing 0-ULP；Vivado 单样本定向 `xsim` 行为/周期测量；§5.7 基线与目标对比 | H3 测试套件、xsim 证据、0-ULP/周期报告 |
| `V-STATIC-H3` | 只读静态验收：仅 ADR-0014 §2 HW-3 授权范围；当前代能力位/描述符 H3-DR 冻结与 spec 单一真源（`gen_contracts --check`/tamper；无旧 reserved-bit/旧 bitstream 行为保持要求）；精确整数/causal 语义保持声明与 0-ULP 测试有效性；compiler/runtime 能力门控/确定性诊断/显式 CPU fallback（无旧编码 fallback）；无跨 descriptor/step/tile 重叠/多引擎/异步调度器/假重叠；无板卡/范围外改动、无绝对路径、`git diff --check` | H3 静态验收报告 |
| `V-SIM-H3` | 只读仿真验收：H3 全部 Norm/Softmax 0-ULP 矩阵（含 causal/边界/奇数列/双 dtype/ZP/clamp）、当前能力启用正向/缺失或不匹配确定性拒绝负向、真实 HWTileDesc C mock backend/CommandRing 0-ULP、Vivado 单样本定向 `xsim`（缺失记录 `INCOMPLETE`/`BLOCKED` 不得 PASS）、周期模型/实测（标注 analytic vs xsim，不作无依据声称）、§5.7 基线→实测→目标对比；审查 skip；禁止慢速大图 `migen.sim`；**无板级测试** | H3 仿真/0-ULP/xsim 验收报告 |

**出口条件**: H3-DR 冻结记录存在；`gen_contracts.py --check` 绿；H3 能力位下 Norm/Softmax 全矩阵 0-ULP（含 causal 语义）并通过真实 HWTileDesc C mock backend/CommandRing 路径与单样本定向 `xsim`；当前 clean-build bitstream↔package 配对正向通过（`feature_mask`/`required_features`/`hw_geometry`）；能力缺失/不匹配确定性拒绝负向通过（无旧编码 fallback；无旧 bitstream/旧 package 兼容测试）；§5.7 性能目标阶段前填定并报告（xsim/周期证据区分 analytic 与实测，未达成按缺陷路由）；H3 独立提交可回滚（回滚 = revert 当前树对应提交并 clean rebuild；不承诺旧 bitstream/旧 package 仍可运行）；**无板级测试（Phase 8 `V-HW-FINAL` 再验证生产路径）**。

---

### Phase 8 — Observability/CI/文档收尾与最终验收（预计 1–2 周）

**目标**: 防止复杂度回流，完成可复现文档/CI/工具与最终硬件验收（仅生产 `npu://`/`baremetal://` 路径；无 legacy 引用；目标 v6-only 已由 Phase 4 达成，Phase 8 最终确认无 v4/v5/旧版本接受路径，旧版本/未知版本确定性拒绝 `LITENPU_ERR_BAD_ABI`；**〔E-08/E-09 clean-build〕确认 ADR-0014 H1-H3 生产路径与 Hn-DR 冻结的当前代能力/描述符一致，当前 clean-build bitstream↔package 配对正向 + 不匹配/不支持确定性拒绝负向，无旧 bitstream/旧 package 兼容要求**）。**〔执行澄清 E-01〕**: Phase 8 是唯一执行板级测试的阶段，`V-HW-FINAL` 负责真实板卡 smoke/0-ULP；Phase 8 之前仅仿真/主机测试，R2 板级前置门禁已由 R2-SIM 取代。**〔E-07〕**: `V-HW-FINAL` 不验证/不宣称冻结 ABI v3 + H1-H3 不提供的硬件 step/tile 重叠；仅验证实际 ABI v3 顺序执行/多核/调度器/reloc/几何与 H1-H3 已落地能力。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-TEST` | 整理 `test/profiling/` 为正式可复用工具（文档/schema/family scripts/baseline compare）；对齐 `litenpu_profile.h` phase counters 与 `bench/profiler/` 字段；明确测量口径（新 runtime/mock/emulator 模拟周期、板级真实耗时、proxy shape；区分 analytic 与 xsim/实测）；清理剩余慢速 `migen.sim` 大扫描依赖与 `test/README.md` 文档漂移（补全遗漏测试/目录、Tier C 环境变量说明、禁止 `--tiers all`）；将架构边界、v6-only/旧版本拒绝 ABI 测试、layout/ExecutionPlan 契约测试、真实 HWTileDesc/reloc 测试、capability matrix、family/matrix smoke、结构性能 gate、**Phase 5 调度器/驻留/BO pin/串行执行器测试与 H1-H3 当前能力启用正向/能力缺失或不匹配确定性拒绝负向/0-ULP 测试（无旧编码 fallback）**纳入 canonical 测试/CI；增加可选 sanitizer/fault 测试计划 | 工具链、CI 门禁、基线对比报告 |
| `IMP-ARCH` | 完成 `doc/ARCHITECTURE.md`、`doc/adr/`（含 ADR-0005–0014 与 ADR-0013）、`doc/COMPATIBILITY.md`；归档旧报告并建立索引；更新 README 链接；输出 RTL enabler handoff（**ADR-0014 H1-H3 已实现能力/验证与剩余 MF-04/未来多引擎/异步调度器 handoff**）；确认无 legacy/旧版本兼容声明残留、无 LPT1 伪硬件模板/假重叠陈述；确认 E-09 clean-build 策略与旧版本确定性拒绝/当前 bitstream-package 配对说明一致；确认 B1 文档门禁/ADR 0005–0014 持续存在 | 完整文档与 handoff |
| `IMP-BUILD` | 最终核验/清理剩余 deprecated shim/旧脚本/未使用 Makefile 片段（legacy LXSL/software/src 已在 Phase 3B 硬删除）；确认生产/测试/打包树无 LXSL/重复 backend/legacy headers/旧 URI 别名；更新 `setup.py`/`pyproject.toml`/安装规则（含 H1-H3 spec/生成物/新模块打包）并增加离线安装+导入检查（输出到相对 `build/`）；清理固定设备/系统路径默认值；确认新增文档被 Git 跟踪；全仓无硬编码绝对路径 | 清理与打包验证 |
| `V-STATIC-P8` | 全仓静态验收：架构边界全绿无非授权例外、无 adapter 越界 include、无生产/测试/打包 legacy 引用、v6-only 与 v4/v5/未知版本 clean reject 契约一致、public header/UAPI/ABI 快照一致、layout/ExecutionPlan 边界与无动态 hook 规则通过、打包/安装规则与目录一致、文档跟踪有效（ADR 0005–0014 与 ADR-0013 存在、权威文档无缺失）、无绝对路径、**〔E-07/E-08/E-09 clean-build〕RTL 改动严格限于 ADR-0014 H1-H3 授权表面且无多引擎/异步调度器 RTL，无 LPT1 伪硬件模板，无假重叠/硬件队列/等待位宣称，真实 HWTileDesc/reloc/BASE_REG/OP_SET_BASE 对齐，H1-H3 当前代能力位/描述符 Hn-DR 冻结/spec 单一真源与确定性诊断/显式 CPU fallback（无旧编码 fallback）逻辑完整，无旧 bitstream/旧 package 兼容接受测试/fixture**、文档与实际一致 | 最终静态验收报告 |
| `V-SIM-P8` | 全量快速回归：canonical unittest（审查 skip）、`verify_harness.py` 显式 tier 快速矩阵（新 runtime/mock/emulator，无 legacy LXSL/software/src）、`test/model_matrix` SW 矩阵、架构/v6-only+旧版本拒绝/layout/ExecutionPlan 契约/真实 HWTileDesc/reloc/调度器/驻留/BO pin/串行执行器/capability/结构性能/安装导入/sanitizer/负向测试；**H1-H3 当前能力启用正向 + 能力缺失/不匹配确定性拒绝负向证据（无旧编码 fallback、无旧 bitstream/旧 package 兼容测试）与定向单样本 `xsim` + 0-ULP 证据**；禁止慢速大图 `migen.sim`；日志保存到 `build/refactor/verify/P8/` | 最终仿真验收报告 |
| `V-HW-FINAL` | 最终硬件验收 agent（**Phase 8 唯一板级阶段**，负责硬件测试）：按下方流程在真实板卡上验证重构后的**生产路径**（`npu://`/`baremetal://`，无 legacy LXSL/过渡路径），覆盖代表性纯硬件模型、fallback、重复/批量/多 context（slot）0-ULP 对照 `GoldenTileEmulator`、phase counters/cycles；覆盖 Phase 7 的 cache/L2/IRQ/DMA/range-sync 板级项与 **ADR-0014 H1-H3 已落地当前代能力生产路径（对应 feature 位当前 bitstream，真实 HWTileDesc/reloc/地址绑定、32B-DMA `SWAP_MID`/`CONCAT`/N-tail、tail/small-M/W4、Norm/Softmax causal 0-ULP；当前 clean-build bitstream↔package 配对正向 + 不匹配/能力缺失确定性拒绝负向 `LITENPU_ERR_HW_CAPS_MISMATCH` 等；无旧 bitstream/旧 package 兼容测试）**；**不要求/不宣称硬件 step/tile 重叠（ABI v3 与 H1-H3 不提供）**；记录 commit、bitstream、hw_manifest、模型/shape、环境变量与结果；无板卡/串口/JTAG/Vivado 时报告 `BLOCKED`，不得视作 PASS；缺陷路由修复后重新静态/仿真/硬件验收 | 最终硬件验收报告 |

**最终出口条件**: `V-STATIC-P8`、`V-SIM-P8`、`V-HW-FINAL` 全部 PASS；canonical 测试、架构边界、结构性能、family/matrix smoke、调度器/驻留/BO pin/串行执行器测试全绿；生产树/测试/打包无 legacy 残留、无 v4/v5/旧版本兼容接受路径（仅 v6-only + 旧版本确定性拒绝负向测试；旧 bitstream/旧 package/旧编码无兼容义务）；开源安装/导入验证通过；新维护者可仅通过 `doc/ARCHITECTURE.md` 理解生产路径、边界与测试方法；**〔E-07/E-08/E-09〕RTL 仅包含 ADR-0014 H1-H3 授权改动且 `V-HW-FINAL` 已验证当前 ABI v3 执行语义 + H1-H3 生产路径与当前 bitstream/package 配对/拒绝；无 LPT1 伪硬件模板/假重叠宣称，不宣称硬件 step/tile 重叠**；`software/pcie_boot_rom/` 与所需头保留；文档门禁（ADR 0005–0014 与 ADR-0013 存在、权威文档已恢复/跟踪）维持通过；**板级测试仅在本阶段执行（E-01）**。

---

## 5. 统一验证命令矩阵

> 所有命令在仓库根目录执行；使用相对 `build/` 与已有环境变量；根据实际环境选择 `source env.sh` 及 `litenpu_source_vivado`。禁止写入绝对路径。

### 5.1 环境准备

```sh
source env.sh
# 仅在 Vivado/xsim 或相关工具未在 PATH 时需要：
litenpu_source_vivado
export LITENPU_BUILD_DIR=build   # 默认值，所有产物统一落在相对 build/ 下
export PYTHONDONTWRITEBYTECODE=1
```

### 5.2 Phase 静态/软件/ABI 快速门禁

```sh
python3 -m unittest \
  test.test_common_abi \
  test.test_hw_features_and_gating \
  test.test_targets_contract \
  test.test_targets_rk_xcku5p \
  test.test_soc_u7 \
  test.test_deploy_scripts \
  test.model_matrix.test_model_matrix -v

python3 -m unittest \
  test.test_compiler_u1_u3 \
  test.test_core_u4 test.test_core_subengines_rtl test.test_dma_u5 \
  test.test_runtime_u6 test.test_cmd_ring test.test_p1_2_pipeline \
  test.test_p2_1_p3_1 test.test_multi_output_e2e test.test_e2e_operator_matrix \
  test.test_v4_rtl_and_compiler_ext test.test_v4_session_layout_and_bundle \
  test.test_v4_driver_linux_and_runner test.test_v4_kernel_graph_and_uapi \
  test.test_v4_mf01_runner_baking test.test_v4_mf02_input_prepack -v
```

- Phase 0 处理后，Phase 末可使用 canonical discover：
  ```sh
  python3 -m unittest discover -s test -v
  ```
  验证 agent 必须审查 `-v` 输出中的 skip 数量/原因；因缺失 Vivado/RISC-V GCC/ORT 库/平台模块导致的 RTL/交叉编译/适配器证据不得计为通过。
- **Phase 2 / 3A / 4 契约/负向门禁补充（E-02/E-04/E-09 clean-build）**：**Phase 2 保留当前 v5 baseline/ABI/corruption 测试**（历史当前树基线，不改 package ABI，不构成旧版本兼容承诺）；Phase 3A 增加 v6 schema/validator 测试与 **v4/v5 clean-reject 负向测试（无 v4/v5 接受 fixture）**，并新增 layout algebra Python/C/emulator parity property tests、ExecutionPlan schema/validation tests、boundary lint（禁止批准模块外 layout/stride/tail 逻辑、禁止动态 hook/callback、禁止 legacy 引用/旧 URI 别名、禁止 `software/src` 编译）；Phase 3B 执行 legacy 硬删除与 harness 路径迁移，并尽可能激进删除 legacy-only 测试/fixture/兼容 shim/baseline 例外/过时兼容文档（A-07 替代路径 green 前提；不删 v4/v5 接受路径）；Phase 4 实际切换 v6-only compiler+loader、移除 v4/v5 接受路径/旧 reader/旧编码 fallback/接受 fixture 并将端到端 clean-reject 负向测试（`LITENPU_ERR_BAD_ABI`）纳入 Phase 4 出口；当前 bitstream↔当前 package 仅按 `feature_mask`/`required_features`/`hw_geometry` 配对，不匹配确定性拒绝（`LITENPU_ERR_HW_CAPS_MISMATCH` 等）。Phase 4/5 起运行新 runtime/mock/emulator 0-ULP；任何 legacy/旧编码/旧兼容接受测试或 fixture 残留均视为验收失败（历史 ADR/计划明确标注 superseded 的说明与 clean-reject 负向测试除外）。
- **〔增补 A-03；执行澄清 E-03〕契约单一真源门禁（Phase 2 起，Phase 2 出口交付物）**：`python3 tools/gen_contracts.py --check` 必须退出码 0；篡改任一生成物后必须失败。当前 `spec/capability_geometry.json`、`tools/gen_contracts.py` 与生成常量头已落盘且 `--check` 通过；tamper 反向测试在 `test/test_abi_compat.py`（test_09）与 `test/test_capability_matrix.py`（test_06）中通过（combined 20/20 全绿）。
- **〔增补 A-01；执行澄清 E-05；E-07/E-08 修订〕文档门禁（Phase 2 起）**：`doc/adr/0005-*.md` … `0012-*.md` 存在（Phase 3A 起并检 ADR-0013/0014 及最终权威文档同步），且 `git status --porcelain doc/` 对已跟踪权威文档无 `D` 状态（见 §0.2 阻塞项 B1；B1 已解除，门禁继续保留）。
- **〔增补 A-22〕step-kind 覆盖率矩阵（Phase 4 起为硬门禁）**：`python3 -m unittest test.test_step_kind_coverage -v` 必须在真实模型矩阵（`resnet18`/`mobilenetv3_small`/`bert_base`/`vit_b16`/`yolov8n_w4`）上全绿；任何"需要新增 step kind"的算子必须在此失败，**不得**在 Phase 4/5 通过扩枚举绕过（§2 约束 13）。
- **〔E-07/E-08 增补门禁命令〕**
  ```sh
  # Phase 4 起：真实 HWTileDesc/reloc + C mock backend/CommandRing 0-ULP（在 test_reloc_contract/test_plan_executor_serial 中落地）
  python3 -m unittest test.test_reloc_contract test.test_plan_executor_serial -v

  # Phase 5 起：运行期调度器/多模型驻留/BO pin/context 并发/串行 plan executor
  python3 -m unittest \
    test.test_runtime_scheduler \
    test.test_model_residency \
    test.test_bo_pin_lifecycle \
    test.test_context_concurrency \
    test.test_plan_executor_serial -v

  # Phase 3A/4/5：静态/schema/mock-only 语义测试 + ABI v3 不支持计划负向测试（不作硬件重叠证据）
  python3 -m unittest test.test_plan_schedule test.test_tile_pipeline -v

  # Phase H1/H2/H3：能力单一真源 + clean-build 当前 bitstream↔package 配对正向/能力缺失或不匹配确定性拒绝负向（无旧 bitstream/旧 package 兼容测试、无旧编码 fallback）；xsim 单样本定向
  python3 tools/gen_contracts.py --check
  python3 -m unittest test.test_capability_matrix test.test_hw_features_and_gating -v
  # 每相 Hn-DR 冻结定向 microbench 模型/特征表达式后执行（缺 xsim 记 INCOMPLETE/BLOCKED）：
  python3 test/verify_harness.py --tiers ir,emulator,mockplan,xsim \
    --features "<Hn-FEATURE-EXPR>" --models "<Hn-DIRECTED-MODEL>" \
    --distributions uniform --work-dir build/refactor/verify/Hn/xsim \
    --out-json build/refactor/verify/Hn/xsim/report.json
  ```
  上列新型测试名/定向模型名以各阶段实际落地并在 `test/README.md` 登记为准；`test_plan_schedule.py`/`test_tile_pipeline.py` 只允许 static/schema/mock-only 断言，不得作为硬件并发/重叠证据。

### 5.3 快速软件 0-ULP 与 matrix smoke（禁止 `migen_sim`）

> Phase 3 硬切换后 `c_sw` 若保留必须运行在**新 plan/runtime/mock/emulator** 实现上，不得编译 `software/src` 或依赖 LXSL/task scheduler；旧 `software/src`/LXSL 路径已删除，无过渡 shim。

```sh
# SW 三层快速 sweep（micro/medium；c_sw 为迁移后的新 runtime/mock/emulator 路径）
python3 test/verify_harness.py --tiers ir,emulator,c_sw --features FULL \
  --scales micro,medium --distributions uniform,boundary,checkerboard \
  --work-dir build/refactor/verify/harness_sw \
  --out-json build/refactor/verify/harness_sw/report.json

# Model matrix SW sweep（migen_sim 被拒绝，xsim 由显式 tier 控制）
python3 test/model_matrix/run_matrix.py --tiers ir,emulator,c_sw \
  --work-dir build/refactor/verify/model_matrix_sw \
  --out-json build/refactor/verify/model_matrix_sw/report.json

# 大模型只用快速 SW tier（禁止 migen_sim）
python3 test/verify_harness.py --tiers ir,emulator,c_sw --features FULL \
  --scales micro,medium,large --distributions uniform,boundary \
  --work-dir build/refactor/verify/harness_large_sw \
  --out-json build/refactor/verify/harness_large_sw/report.json
```

### 5.4 单样本定向 RTL/xsim 证据

```sh
# 选定模型 + 单样本/少量分布；确认 xvlog/xelab/xsim 可用（否则报 INCOMPLETE/BLOCKED）
python3 test/verify_harness.py --tiers ir,emulator,c_sw,xsim --features FULL \
  --models micro_gemm_odd_m1,micro_pointwise_dma_odd,micro_uint8_asym_odd_hw,medium_bert_encoder_s29 \
  --distributions uniform \
  --work-dir build/refactor/verify/harness_xsim \
  --out-json build/refactor/verify/harness_xsim/report.json

# matrix 选择性 RTL：每行单样本
python3 test/model_matrix/run_matrix.py \
  --models resnet18,mobilenetv3_small,bert_base,vit_b16,yolov8n_w4 \
  --tiers ir,emulator,c_sw,xsim \
  --work-dir build/refactor/verify/model_matrix_xsim \
  --out-json build/refactor/verify/model_matrix_xsim/report.json
```

### 5.5 最终硬件验证流程（`V-HW-FINAL`）

> **〔执行澄清 E-01；E-07/E-08 修订〕执行时点**: 本节流程**仅在 Phase 8 由 `V-HW-FINAL` 执行**；Phase 8 之前**不做任何板级测试**（各阶段门禁只用仿真/主机/单测证据）；原 Phase 3B 前的 R2 板级 smoke 已由无板卡依赖的 R2-SIM 仿真/主机生产路径 smoke 取代（见 §5.8）。Phase 8 无板卡/串口/JTAG/Vivado 时只能报告 `BLOCKED`，不得以 legacy 流程替代 PASS。**〔E-07/E-08；E-09 clean-build〕** `V-HW-FINAL` 覆盖实际 ABI v3 + ADR-0014 H1-H3 已落地能力生产路径（对应 feature 位 bitstream、真实 HWTileDesc/reloc/绑定；当前 clean-build bitstream↔package 配对正向 + 能力缺失/不匹配确定性拒绝负向 + H1/H2/H3 定向 0-ULP + 适用处显式 CPU fallback/确定性诊断；无旧 bitstream/旧 package/旧编码兼容义务），**不验证/不宣称冻结 ABI v3 + H1-H3 不提供的硬件 step/tile 重叠**；H1-H3 的板级证据仅在本阶段执行，无板卡/工具仍为 `BLOCKED`。

```sh
# 1) 快速 elaboration/打包检查（不跑 Vivado 综合）；如无现成 bitstream 再做完整构建并记录配置
python3 deploy/build_hw.py --target targets/xc7k70t_litenpu_baremetal.py \
  --features CNN --output-dir build/refactor/hw --no-compile-gateware

# 2) Bundle 预检（相对路径解析/manifest/模型输入校验；production 路径，无 legacy LXSL firmware）
python3 deploy/bundle.py --hw-dir build/refactor/hw \
  --model <model>=<model_path.onnx> \
  --output-dir build/refactor/bundle --quiet
python3 bench/run_hw_test.py --bundle build/refactor/bundle --bundle-only \
  --work-dir build/refactor/hw_test_pre

# 3) 板级运行（严格串行；--load 仅易失 SRAM；禁止 --flash）
#    使用较小模型/--bundle 或 --onnx + --samples 1 避免默认 MNIST 训练耗时
python3 bench/run_hw_test.py \
  --hw-dir build/refactor/hw \
  --work-dir build/refactor/hw_test \
  --port "${UART_PORT:?Set UART_PORT}" \
  --baud "${UART_BAUD:-115200}" \
  --load --samples 1 \
  --out-json build/refactor/hw_test/hw_test_results.json

# 4) Harness 多模型板级 0-ULP（严格串行，单进程；fpga tier 仅生产路径，无 LXSL）
python3 test/verify_harness.py --tiers ir,emulator,c_sw,fpga \
  --hw-dir build/refactor/hw --load \
  --port "${UART_PORT:?Set UART_PORT}" \
  --baud "${UART_BAUD:-115200}" \
  --scales micro,medium --distributions uniform,boundary \
  --work-dir build/refactor/verify/harness_fpga \
  --out-json build/refactor/verify/harness_fpga/fpga_report.json
```

- 目标平台可切换为 `targets/rk_xcku5p_litenpu_baremetal.py` 或 PCIe/Linux 目标；PCIe 流程先用 `deploy/pcie_reload.sh --bitstream build/refactor/hw/fpga.bit --dry-run` 预检，再执行易失加载。
- **最终硬件路径要求（ADR-0012）**: Phase 3B 硬切换后 **不存在** `firmware/legacy_lxsl/`、`deploy/legacy_lxsl.py`、`LXSLClient`/串口 scheduler parser/transport 或 `--legacy-lxsl` 过渡路径；deploy/bundle/bench/harness 必须走重构后的生产 `npu://`/`baremetal://` 路径（及迁移后的新 plan/runtime/mock/emulator 验证链路），不得再构建或依赖 legacy LXSL scheduler firmware。无板卡或生产路径未就绪时 `V-HW-FINAL` 只能报告 `BLOCKED`，不得以 legacy 流程替代 PASS；最终 `V-HW-FINAL` 必须验证重构后的生产路径且仓库无 legacy 引用。本流程仅 Phase 8 执行（E-01；Phase 8 前无板级测试要求）。
- 上列命令中的 package/模型为 ABI **v6-only**（Phase 4 已完成 v4/v5 接受路径移除，E-02）：不得提供/使用 v4/v5 package acceptance 参数或 fallback；v4/v5/损坏包必须干净拒绝。

### 5.6 产物与验收报告规则

- 静态/仿真/硬件验收日志与 JSON 均写入 `build/refactor/verify/Pn/<agent>/...`；不提交生成物。
- 每个阶段报告包含：commit hash、环境变量/工具版本、执行命令、通过/失败/skip 统计、缺陷列表与修复复验记录、结构指标对比（相对 P0 baseline）。
- **〔增补 A-15；E-01/E-05/E-07/E-08 修订〕报告必须额外包含**：**(a)** §5.7 对应行次的"基线 → 实测 → 目标 → 达成/未达成"四列；**(b)** plan 资源预算实测值（A-06）；**(c)** oracle 独立性检查结论与 golden 语料版本号（A-05）；**(d)** 若本阶段含删除动作，R1 在删除前后的两次复跑日志（A-07，Phase 3B 同时附 R2-SIM 复跑）；**(e)** 若存在经批准的 `BLOCKED` 偏离：Phase 8 前无板卡不属于偏离/不阻止门禁；仅 Phase 8 `V-HW-FINAL` 无板卡/工具时记录 `BLOCKED` 条目、批准人与消除条件；**(f)** reloc 条目数与**真实 64B `HWTileDesc`** 模板字节数实测（A-17/E-07，含 `BASE_REG`/`OP_SET_BASE` 绑定结果与 C mock backend/CommandRing 0-ULP 证据）；**(g)** plan 基数与 context 并发规则的验证命令与结果摘要（A-18/A-19）；**(h)** 〔E-07〕**plan 静态潜在可重叠候选比（`overlap_potential_ratio`，仅诊断，不称硬件重叠率）**、tile 数、几何指纹拒绝用例结果、step-kind 覆盖率矩阵状态（A-20/A-21/A-22）；**(i)** 〔E-07〕依赖推导统计（边数 / 伪依赖数 / 静态候选数）、`pipe_depth` 声明与 ABI v3 拒绝结果、tile workspace 份数（A-23/A-24；不作硬件流水证据）；**(j)** 〔E-07/ADR-0013〕运行期调度器/多模型驻留/BO pin/取消/reset/队列/准入实测（多核并发/活跃核、queue depth/backlog/满错误、admission OOM required/available、BO pin 负向、cancel/reset 延迟等）与 `test_plan_schedule`/`test_tile_pipeline` 仅 static/mock-only 的声明；**(k)** 〔E-08/ADR-0014；E-09 clean-build〕H1-H3 每相 Hn-DR 当前代能力位/描述符冻结记录、`gen_contracts --check`/tamper、当前 clean-build bitstream↔package 配对正向（`feature_mask`/`required_features`/`hw_geometry`）与能力缺失/不匹配/不支持特性确定性拒绝负向（无旧编码 fallback；无旧 bitstream/旧 package 兼容测试）、0-ULP、单样本定向 `xsim`（含 skip/`BLOCKED` 状态）、§5.7 H 指标基线→实测（标注 analytic vs xsim/实测），并明确无板级测试。
- 任何 skip 必须列明原因；RTL 工具缺失、板卡缺失等不得伪装成 PASS。
- 〔2026-12-16 用户裁定〕验证报告必须给出证据登记表（测试目标 → 上次 green 日志 + 覆盖文件/hash）并区分 fresh / reused-with-hash / skipped；后续 phase 大幅减少不必要的重复测试与独立 test-only agent，未改覆盖文件的测试不得重复执行。

### 5.7 〔增补 A-13〕性能/资源目标与度量矩阵

> 规则（A-08）：下表"目标"列必须在阶段执行**前**由 `ORCH` 用 P0 baseline 数字填定；**空目标视为门禁未定义，该阶段不可 PASS**。基线来源：`python3 tools/capture_baseline.py`（`build/refactor/baseline/baseline.json`）与 `python3 tools/capture_structural_baseline.py`（`build/refactor/baseline/structural_baseline.json`）。表中已观测到的基线为 2026-12-16B 实测值；未采集项明确标注"未采集"，目标列已由 ORCH 填定（含 Phase 4 实测值，详见对应行与表下注），不再留空目标。

| 指标 | 定义 / 来源 | 已观测基线 | 目标（执行前填定） | 门禁阶段 |
|---|---|---|---|---|
| 运行时最大单文件行数 | `wc -l driver/common/*.c` | 5996（`litenpu_runner.c`） | `<= 2500 行/文件（Phase 5 拆分后）` | P5 |
| layout/stride/tail 逻辑出现模块数 | 历史字面 grep（仅信息性，**不作验收判据**）：`grep -l -e stride -e STRIDED -e PAD64 driver/common/*.c`；权威语义门禁（非 legacy runtime 路径；legacy `litenpu_cmd_builder*.c` descriptor emitter 明确排除、冻结至 Phase 6 removal）：批准 layout 模块（`litenpu_layout.c` / `litenpu_layout_f32.c` / `litenpu_layout_runtime.c` + `litenpu_layout_view.c` helper）+ `session_io` 边界之外 **0** 处 layout/stride/tail transform 或 derivation logic | **7 / 8 个模块**（`runner` 173 处、`cpu_fallback` 153 处、`session` 74 处）；当前字面 grep 实测 **22 / 31 个模块**（`litenpu_layout.c` 107、`litenpu_session_io.c` 90、`litenpu_layout_view.c` 84、`litenpu_cpu_step.c` 67、`litenpu_layout_runtime.c` 64、`litenpu_cmd_builder.c` 62 等；冻结 v6 descriptor/interface 字段 `row_stride*`、`stride_h/w`、`STRIDED`/`PAD64` 常量跨模块出现造成的字段名误报，含新批准 `litenpu_layout_f32.c`/`litenpu_layout_runtime.c` 与 legacy `litenpu_cmd_builder*.c`；历史字面目标 1 **未达成**，如实保留、不作验收判据） | **〔ORCH 指标澄清〕** 权威 Phase 5 语义门禁（非 legacy runtime 路径）= 批准 layout 模块（显式批准实现模块 `litenpu_layout.c`/`litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c` helper，声明仅在 `litenpu_layout.h`/`litenpu_layout_view.h`）+ `session_io` 边界之外 **0** 处 layout/stride/tail transform 或 derivation logic（executor/loader/validator/runner/liveness/CPU fallback/step 均调用批准 `lp_layout_*` helpers），由 `tools/check_layers.py` layout ownership/header 规则（`scan_layout_primitive_ownership`，含未批准 `litenpu_layout*.c/.h` 路径拒绝）+ `test/test_p3a_boundary_rules.py` + `test/test_plan_executor_serial.py`/`test/test_runner_row_resolution.py`/`test/test_layout_runtime_residuals.py` 静态 body/pattern 守卫执行；**显式排除**：legacy `litenpu_cmd_builder*.c` descriptor emitter 仍含 layout/stride 算术，冻结至 Phase 6 removal（dual-emitter plan），不宣称跨 legacy emitter 0 违规；原字面目标 **1** 因冻结字段名误报不再作为验收标准（**不宣称已达成**） | P5 |
| plan 常驻字节数 | package v6 plan section size | 无（v5 无 plan section） | `<= 256 KiB/必需模型 proxy；Phase 4 实测: resnet18 84,672 / mobilenetv3_small 126,016 / bert_base 109,248 / vit_b16 193,984 / yolov8n_w4 35,264 B（micro_gemm_odd_m1 8,128 B）` | P4 / P5 |
| descriptor 数 / step 数 | plan stats | 无 | `<= 1024 templates/step 上限且每 plan <= 4096 templates（schema limits）；Phase 4 实测 max 274 templates/plan, max 42 steps（mobilenet 31/bert 42）；required 5 全部满足` | P4 / P5 |
| tile 数（descriptor 模板条数）/ 每 step 平均 tile 数 | plan stats（A-21 tile 级产物） | 无（v5 plan 未定层次） | `全部必需模型 <= 1024 templates/plan；bert_base 实测 106 templates / 42 steps（平均约 2.52）；mobilenetv3_small 最大 274 templates / 31 steps` | P4 / P5 |
| **〔E-07〕plan 静态潜在可重叠候选比**（原“重叠率”；可重叠相邻 step 对 / 总相邻 step 对） | plan schedule 静态统计（A-20/A-23，仅诊断） | 无（v5 全串行，视作 0） | `无需 >0，不作硬门禁；Phase 4 静态实测 resnet18 0.0000 / mobilenetv3_small 0.0000 / bert_base 0.0488 / vit_b16 0.0663 / yolov8n_w4 0.0385 / micro 0.0000（仅诊断，不称硬件重叠率）` | P4 / P5 诊断 |
| **〔E-07〕`tile_loop` 声明 `pipe_depth` / workspace 份数** | `tile_loop.pipe_depth` 静态统计 + 静态池算式（A-24） | 无（视作 0） | `ABI v3 默认/可执行 pipe_depth=0；Phase 4 全部必需模型 emitted pipe_depth=0，workspace copies=1；pipe_depth>0 确定性拒绝 UNSUPPORTED_OP 已通过；裸机最大 K 容量算式由 Phase 5 补`（**不再要求 `pipe_depth≥2` 模型占比 >0**） | P4 / P5 |
| descriptor 模板字节数 / reloc 条目数 | package v6 plan+reloc section size（真实 16×u32 `HWTileDesc` + 32-bit 偏移/space 绑定） | 无（v5 无 plan/reloc section） | `schema 上限 max_template_bytes=65536/step、max_relocs=8192；Phase 4 必需模型实测 templates: resnet 82(5248B), mobilenet 274(17536B), bert 106(6784B), vit 224(14336B), yolo 42(2688B); relocs 325/1298/402/887/165；全部满足上限` | P4 / P5 |
| **〔E-07〕真实 `HWTileDesc` 模板/reloc + C mock backend/CommandRing 0-ULP** | `test_reloc_contract`/`test_plan_executor_serial`；patch 后与 `litenpu_hw_tile_desc_t` 参考逐字节一致、`AddrSpaceID`/`BASE_REG`/`OP_SET_BASE` 绑定正确 | 无（Phase 3A 已独立验证（`V-STATIC-P3A`/`V-SIM-P3A` PASS）并在工作树落盘真实 64B `HWTileDesc`/32-bit reloc 模板，随 Phase 3A 提交纳入跟踪；C mock backend/CommandRing 0-ULP 仍为 Phase 4 起硬门禁） | **真实模型矩阵全部通过（硬门禁，Phase 4 起）；Phase 4 硬门禁已通过：`test_reloc_contract` + `test_plan_executor_serial` 16 tests 0-ULP（默认 base_reg 3 templates/12 relocs；OP_SET_BASE 模式 11 templates/20 relocs；双 BO base map 地址无关；全零权重正向；C mock default CommandRing）** | P4 / P5 |
| 依赖边数 / 被消除的伪依赖数 | compiler 冲突分析统计（A-23） | 无 | `waits 全部由区间冲突分析推导（无手写兜底），清空 waits 必须被拒绝；Phase 4 实测 direct/closure edges: resnet 53/66, mobilenet 355/465, bert 514/819, vit 307/493, yolo 52/75；eliminated false deps 0/0/42/35/3；伪依赖按定义仅统计，不作伪造证据` | P4 |
| context 数 × workspace 上限 | context 配置 + 静态池算式 | 无（v5 为隐式单状态） | `Phase 5：host/mock 支持 N>=4 context 并发 0-ULP 与同 context 串行/BUSY 合约；裸机以显式 static pool/allocator 给出可配置 N 上限与每 context workspace 上限并在 load/context-create 准入，无全局串行锁；不得静默 eviction（A-19）` | P5 |
| **〔E-07/ADR-0013〕运行期调度器/驻留/准入指标**：多核并发/活跃核数、queue depth/backlog/满错误、context/model 驻留占用、admission OOM 诊断、BO pin 负向、取消/reset 延迟 | `test_runtime_scheduler.py`/`test_model_residency.py`/`test_bo_pin_lifecycle.py` + `litenpu_diag`/host mock/板级（Phase 8） | 未采集（现有 per-core ring/deferred/job slot 雏形未纳入本表） | `Phase 5：host/mock 多核并发/活跃核、queue depth/backlog/满错误、context/model 驻留占用、admission OOM required/available、BO pin free->BUSY、cancel/reset 延迟均有确定性测试覆盖；Phase 7 补 kernel/user 一致性；Phase 8 仅板级实测（区分 host/mock 与板级；不以设备侧 overlap 为指标）` | P5 / P7 / P8 |
| copy passes / staging 双拷贝次数 | `test_perf_structures.py` 结构统计 | 未采集（Phase 0 baseline 未纳入） | `Phase 6：对齐 direct-IO 路径 copy passes 0；需 staging 的 strided/FP32 路径 staging 双拷贝次数 <=1，结构统计与 adapter 测试可测` | P6 |
| heap alloc 次数 / 每 batch | 结构统计 | 未采集（Phase 0 baseline 未纳入） | `Phase 6：每 infer-request 不新增 O(items) heap allocation；buffer reuse/owned/stack/TLS，batch 摊销 per-item alloc=0（Context/BO 预分配除外）` | P6 |
| per-step submit / wait / fence 次数 | `litenpu_diag` + 板级 profile | 未采集（板级仅 Phase 8 测量） | `Phase 7：每个 plan step 提交/fence 次数与静态 step/plan 计数一致，无重复 wait/fence；允许超出 0（既有硬件 K-tile ping-pong 属 descriptor-internal，不计为新 overlap）` | P7 |
| BO 数 / BO_SYNC 次数 / ioctl 次数 | `litenpu_diag` + 板级 profile | 未采集（板级仅 Phase 8 测量） | `Phase 7：model 权重/常量 BO 由 N contexts 共享，BO 数不随 context 数增长；每 batch BO_SYNC/ioctl 精确计数且无冗余 sync（mock/host 静态断言，板级 Phase 8）` | P7 |
| cycles / GOPS（板级） | phase counters + `bench/profiler/` | 未采集（板级仅 Phase 8 测量；历史 analytic 指标非本表实测） | `Phase 7 软件开销可测且相对 P0 不劣化；Phase 8 板级记录实测 cycles/GOPS 并与硬件 baseline 比较（〔E-07〕目标仅来自软件开销削减/多核与既有硬件 K-tile ping-pong 基线，**不归功于不存在的 step/tile 硬件重叠**；H1-H3 收益单列独立测量；板级仅 Phase 8）` | P7 / P8 |
| **〔E-08/H1〕部分字/非对齐 fallback 消除指标**：32B-DMA `SWAP_MID`/`CONCAT`/非对齐 N-tail 的 CPU/hybrid 段数、steps/submissions/syncs、DMA 对齐拒绝数 | H1 host/emulator/C mock backend/CommandRing + 单样本定向 `xsim`；模型矩阵结构统计 | 历史报告基线：32B-DMA sensitivity 下 SEQ_TF 每模型 8 个 SWAP_MID、vit/whisper 各 4 个转 CPU，YOLOv8n 5 个 CONCAT 转 CPU；非对齐 N-tail 存在 `compact_rows_cpu_postpass` hybrid（分析报告值，非 H1 实测） | `H1 定向 host/emulator/C mock backend/CommandRing + 单样本定向 xsim：32B-DMA SWAP_MID/CONCAT/非对齐 N-tail 0-ULP 且 CPU/hybrid 段数和 DMA 对齐拒绝数相对历史基线下降至目标 0；无未依据百分比承诺（E-08）` | H1 |
| **〔E-08/H2〕tail/small-M/W4 开销指标**：逻辑/有效行/N-K/raw padded ratio、M=1/small-M tile 数/padding 工作、W4 weight+header 字节与 `LOAD_GRP_HDR`/reload 次数 | H2 定向 0-ULP/结构计数/mock/xsim；模型矩阵 | 历史报告基线示例：resnet18_w4 报告 padded ratio 1.416、raw ~1.72；dlrm M=1 16x；smollm2_w4 M=19→2 M tiles W4 weight+header 102,400B vs 51,200B 单遍、vit M=50→4 tiles；g16 header +25% 权重流（分析报告值，非 H2 实测） | `H2 定向 0-ULP/结构计数/mock + 单样本定向 xsim：逻辑/有效行/N-K/raw padded ratio 分口径记录且不劣于 H2 基线；M=1/small-M/W4 weight+header bytes、LOAD_GRP_HDR/reload 次数按 H2-DR 冻结目标下降（无未依据百分比承诺）；0-ULP 硬门禁` | H2 |
| **〔E-08/H3〕Norm/Softmax 周期指标**：`NormReduceEngine` 每 row/每模型模拟周期（标注 analytic vs xsim 实测） | H3 单样本定向 `xsim`/周期模型 + mock 行为验证 | 历史分析基线：SEQ_TF baseline Norm+Softmax 占 73.7–78.7% 模拟周期、sensitivity 89.8–92.1%（`c_sw` analytic 公式，非 RTL 实测；vit_w4 80.4%、smollm2_w4 61.0%） | `H3 单样本定向 xsim + mock：Norm/Softmax 0-ULP（含 causal/quantized）且每 row/模型模拟与 xsim 周期低于 H3 前基线；0-ULP/causal 硬门禁（E-08）` | H3 |
| 冷启动到首个 step 下发 | 板级测量（仅 Phase 8） | 未采集（板级仅 Phase 8 测量） | `Phase 8 V-HW-FINAL 记录实测冷启动到首个 step 下发延迟并与硬件 baseline 对比；无预先百分比承诺，缺板卡为 BLOCKED 不得 PASS` | P8 |

> **〔ORCH §5.7 metric clarification — layout/stride/tail row〕** 历史字面基线为 7/8 模块；当前 `grep -l -e stride -e STRIDED -e PAD64 driver/common/*.c` 为 **22/31** 模块（`litenpu_layout.c` 107、`litenpu_session_io.c` 90、`litenpu_layout_view.c` 84、`litenpu_cpu_step.c` 67、`litenpu_layout_runtime.c` 64、`litenpu_cmd_builder.c` 62、`litenpu_layout_f32.c` 49、`litenpu_cmd_builder_ops.c` 32 等；主要是冻结 v6 descriptor/interface 字段名（`row_stride*`、`stride_h/w`、`STRIDED`/`PAD64` 常量）跨模块出现造成的字段名误报，并含新批准 layout 模块与 legacy emitter）；**字面目标 1 未达成**，raw grep 仅信息性记录、不作 Phase 5 验收判据。权威 Phase 5 语义门禁（非 legacy runtime 路径）为"批准 layout 模块（明确批准的纯实现模块 `litenpu_layout.c`/`litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c` helper；`litenpu_layout.h`/`litenpu_layout_view.h` 仅声明）+ `session_io` 边界之外 **0** 处 layout/stride/tail transform 或 derivation logic"，要求 executor/loader/validator/runner/liveness/CPU fallback/step 等非 legacy runtime 路径均调用批准 `lp_layout_*` helpers，由 `tools/check_layers.py` layout ownership/header 规则（`scan_layout_primitive_ownership`，含未批准 `litenpu_layout*.c/.h` 路径拒绝）、`test/test_p3a_boundary_rules.py` 以及 `test/test_plan_executor_serial.py`/`test/test_runner_row_resolution.py`/`test/test_layout_runtime_residuals.py` 静态 body/pattern 守卫执行；**显式排除**：legacy `litenpu_cmd_builder.c`/`litenpu_cmd_builder_ops.c` descriptor emitter 仍含 layout/stride 算术，冻结至 Phase 6 removal（dual-emitter plan），不宣称 legacy emitter 为 0 违规。本轮实现/本地证据见 `build/refactor/P5/FIX_B05_CPU/report.md`、`build/refactor/P5/FIX_B05_ROWS/report.md`、`build/refactor/P5/FIX_LAYOUT_LOC/report.md`、`build/refactor/P5/FIX_CPU_FALLBACK_LOC/report.md`、`build/refactor/P5/FIX_LAYOUT_RESIDUAL/report.md`、`build/refactor/P5/FIX_METRIC_DOCS/report.md`（本地 `check_layers.py` PASS 0 non-baselined；非独立 `V-STATIC-P5` 复验，独立 final static delta 复验与 `V-SIM-P5` 尚未运行/待运行）。

> **Phase 4 实测指标摘要（实现与独立验证证据；`V-STATIC-P4`/`V-SIM-P4` 均 PASS 零剩余缺陷；Phase 4 已就绪可提交 — 不宣称 commit hash）**：来源 `build/refactor/P4/BENCH/plan_budget.json`、`build/refactor/P4/TESTC/matrix/report.json`、`build/refactor/P4/WP5C/full/report.json` 与 `build/refactor/P4/WP3B/` 报告/指标；独立验证报告：`build/refactor/verify/P4/static/report_r2.md`（原始 `report.md`）、`build/refactor/verify/P4/sim/report_r2.md` 与 `report_r3.md`（原始 `report.md`）。
> - **plan 预算**：required 5 模型均 `supported=true`，`supported_plan_bytes_total=549,184 B`；逐模型 `plan_bytes`：resnet18 84,672 / mobilenetv3_small 126,016 / bert_base 109,248 / vit_b16 193,984 / yolov8n_w4 35,264 B（micro_gemm_odd_m1 8,128 B）；全部不超过 256 KiB/proxy 目标。
> - **模板/reloc/step**：resnet18 82 templates(5,248 B)/325 relocs/12 steps；mobilenetv3_small 274(17,536 B)/1,298/31；bert_base 106(6,784 B)/402/42；vit_b16 224(14,336 B)/887/33；yolov8n_w4 42(2,688 B)/165/13；全部满足 `max_template_bytes=65536/step`、`max_templates=4096`、`max_relocs=8192` 上限。最大 274 templates/plan（mobilenetv3_small），最大 42 steps（bert_base）。
> - **静态 overlap 诊断**（仅 `overlap_potential_ratio` 静态结构指标，不称硬件重叠率、不作门禁）：resnet18 0.0000 / mobilenetv3_small 0.0000 / bert_base 0.0488 / vit_b16 0.0663 / yolov8n_w4 0.0385 / micro_gemm_odd_m1 0.0000。
> - **依赖推导统计**（direct/closure edges；eliminated false deps）：resnet18 53/66（0）；mobilenetv3_small 355/465（0）；bert_base 514/819（42）；vit_b16 307/493（35）；yolov8n_w4 52/75（3）；全部 `waits` 由区间冲突分析推导，清空 waits 反向证明通过；伪依赖按定义仅统计，不作伪造证据。
> - **tile_loop/workspace**：全部 required 模型 emitted `pipe_depth=0`，`workspace copies=1`；`pipe_depth>0` 确定性拒绝 `LITENPU_ERR_UNSUPPORTED_OP` 已通过；裸机最大 K 容量算式由 Phase 5 补充。
> - **真实 HWTileDesc/C mock gate**：`test_reloc_contract` + `test_plan_executor_serial` 16 tests 0-ULP（默认 `base_reg` 3 templates/12 relocs；`OP_SET_BASE` 模式 11 templates/20 relocs；双 BO base map 地址无关；全零权重正向；C mock default CommandRing）。
> - **3-tier/step-kind**：required 5 代理 `ir`/`emulator`/`mockplan` 3-tier 0-ULP（`TESTC/matrix/report.json`，5/5 models、6,524 checked bytes）；全 41 行 catalog 3-tier 0-ULP（`WP5C/full/report.json`，41/41 models、37,404 checked bytes，full CPU/layout opcode 覆盖）；`test_step_kind_coverage` 真实 v6 plan 覆盖 required 5 模型。所有指标均为 host/compiler/mock 静态证据，**不含任何硬件 step/tile overlap 宣称**。

- 〔增补 A-13〕未达成项必须列为缺陷并路由修复，**不得**降级为"后续优化"或在下一阶段顺延。

### 5.8 〔增补 A-14；E-01/E-02/E-03 修订〕增补验证命令（R1 / R2-SIM / oracle / plan 预算 / 契约真源）

```sh
# R1：最小垂直切片（Phase 3A 必须绿；Phase 3B 删除后复跑仍须绿）
python3 test/verify_harness.py --tiers ir,emulator,mockplan \
  --models micro_gemm_odd_m1 --distributions uniform,boundary \
  --work-dir build/refactor/verify/R1 \
  --out-json build/refactor/verify/R1/report.json

# oracle 独立性检查（禁止 emulator 复用 runtime 的 layout primitives / cmd emitter）
python3 -m unittest test.test_oracle_independence -v

# 冻结 golden 语料一致性（禁止未走 re-freeze PR 的期望值漂移）
python3 -m unittest test.test_golden_corpus -v

# plan 资源预算（A-06）
python3 tools/plan_budget.py --models resnet18,mobilenetv3_small,bert_base \
  --out-json build/refactor/verify/plan_budget.json

# 契约单一真源一致性（A-03）
python3 tools/gen_contracts.py --check

# 重定位契约：地址无关性 / patch 后逐字节一致 / 负向拒绝（A-17）
python3 -m unittest test.test_reloc_contract -v

# plan 基数契约：v6 恰含 1 个 ExecutionPlan；0 个与 2 个必须干净拒绝（A-18）
python3 -m unittest test.test_plan_cardinality -v

# 并发句柄语义：context 间并发 / context 内 in-order / 同 context 并发返回 BUSY（A-19）
python3 -m unittest test.test_context_concurrency -v

# 〔E-07/ADR-0013，Phase 5〕运行期调度器 / 多模型驻留 / BO pin / 串行 plan executor
python3 -m unittest test.test_runtime_scheduler -v
python3 -m unittest test.test_model_residency -v
python3 -m unittest test.test_bo_pin_lifecycle -v
python3 -m unittest test.test_plan_executor_serial -v

# step 并发表达（〔E-07〕仅静态/schema/mock 顺序等价、非法 waits_on 拒绝、允许重叠仍按序提交；不作硬件重叠证据）
python3 -m unittest test.test_plan_schedule -v

# 冲突闭包：WAW/WAR 冲突但无 waits_on 必须拒绝；清空 waits_on 后真实模型必须被拒绝（A-23）
python3 -m unittest test.test_plan_schedule.AccessConflictClosureTests test.test_plan_schedule.ReverseProofScheduleTests -v

# tile 流水（〔E-07〕schema/冲突/copy 负向 + ABI v3 pipe_depth>0 拒绝；{0,1,2} 数值相等仅 mockplan-only，不作硬件流水证据）
python3 -m unittest test.test_tile_pipeline -v

# 〔E-07，Phase 4 起硬门禁〕真实 64B HWTileDesc 模板/reloc/BASE_REG/OP_SET_BASE + C mock backend/CommandRing 0-ULP
python3 -m unittest test.test_reloc_contract test.test_plan_executor_serial -v

# 〔E-08/ADR-0014；E-09 clean-build〕能力单一真源 + 当前 bitstream↔package 配对正向/能力缺失或不匹配确定性拒绝负向（无旧编码 fallback、无旧 bitstream/旧 package 兼容测试）；每相用 Hn-DR 冻结的定向模型/特征表达式执行单样本 xsim：
# python3 test/verify_harness.py --tiers ir,emulator,mockplan,xsim --features "<Hn-FEATURE-EXPR>" \
#   --models "<Hn-DIRECTED-MODEL>" --distributions uniform \
#   --work-dir build/refactor/verify/Hn/xsim --out-json build/refactor/verify/Hn/xsim/report.json
python3 tools/gen_contracts.py --check
python3 -m unittest test.test_capability_matrix test.test_hw_features_and_gating -v

# tile 级 plan 与 HW 几何指纹：同 feature_mask、不同 TILE_M/SIMD_K 必须逐字段拒绝（A-21）
python3 -m unittest test.test_hw_geometry_fingerprint -v

# step kind 覆盖率矩阵：model_matrix 全算子可表达为既有 step（A-22，P4 起为硬门禁）
python3 -m unittest test.test_step_kind_coverage -v

# R2-SIM：仿真/主机生产路径 smoke（Phase 3B 前置门禁；〔执行澄清 E-01〕取代原 R2 板级 smoke；无板卡依赖）
# 原 R2 板级命令已废弃，Phase 8 前不做板级测试；板级验证命令见 §5.5（仅 Phase 8 V-HW-FINAL）。
# 精确 tier 名由 Phase 3A 在 test/README.md 与 test/harness/pipeline.py 登记（建议 mockplan）；
# 至少覆盖 R1 最小垂直切片 + host/mock 新 plan/runtime 生产路径 0-ULP，且不链接 software/src、不依赖 LXSL。
python3 test/verify_harness.py --tiers ir,emulator,mockplan --models micro_gemm_odd_m1 \
  --distributions uniform,boundary \
  --work-dir build/refactor/verify/R2_SIM --out-json build/refactor/verify/R2_SIM/report.json
```

- 〔增补 A-14；E-01/E-07/E-08/E-09 修订〕`mockplan` 为"新 plan + mock/host runtime" tier 的**建议名**（Phase 3A 定义、Phase 3B 迁移 `c_sw` 时启用；当前 Phase 3A 工作树 `test/harness/pipeline.py` 已登记 `mockplan` 入口且 R1/R2-SIM 定向命令已通过独立 `V-SIM-P3A` 复验（0-ULP，2 samples/24 bytes，0 skips），Phase 3A 已独立验证（`V-STATIC-P3A`/`V-SIM-P3A` PASS）并随本 Phase 3A 提交纳入跟踪）。若最终命名不同，必须在 Phase 3A 的 `test/README.md` 与 `test/harness/pipeline.py` 中显式登记；且**不得**复用已删除的 `c_sw` 名称，以免混淆历史证据。原 R2 板级 smoke 命令已由 R2-SIM 取代；**Phase 8 前不做板级测试**（E-01），§5.5 板级命令仅在 Phase 8 `V-HW-FINAL` 执行；〔E-08〕H1-H3 每相定向单样本 `xsim` 在 Phase Hn 由 `V-SIM-Hn` 执行（缺 Vivado 记 `INCOMPLETE`/`BLOCKED`），不作为 Phase 8 前板级证据。
- 〔增补 A-14；执行澄清 E-03 修订；E-08 修订〕`tools/gen_contracts.py` + `spec/capability_geometry.json` 下 capability/geometry 数据文件为 **Phase 2 出口交付物**（`--check` 退出码 0 + tamper 反向测试；已落盘且 `--check` 通过，tamper 反向测试在 `test/test_abi_compat.py`（test_09）与 `test/test_capability_matrix.py`（test_06）中通过；combined 20/20 全绿）；`test/test_oracle_independence.py`、`test/test_golden_corpus.py`、`tools/plan_budget.py` 归 **Phase 3A**（由 `IMP-TEST` / `IMP-COMP` 实现，并纳入 §5.2 canonical 门禁）；H1-H3 每相在 `Hn-DR` 扩展 spec/生成物能力位并保持 `--check`/tamper 绿。
- 〔增补 A-17/A-18/A-19；E-02/E-03 修订；E-07 修订；E-09 clean-build〕`test/test_reloc_contract.py`、`test/test_plan_cardinality.py` 归 Phase 3A（契约骨架 + property/负向测试；v6 schema/validator + v4/v5 clean-reject 负向测试在 3A，实际接受路径移除/旧 reader/旧编码 fallback/接受 fixture 移除与端到端 clean-reject 升级在 Phase 4，旧版本/未知版本确定性拒绝 `LITENPU_ERR_BAD_ABI`；**真实 64B `HWTileDesc` 模板对齐、32-bit 偏移/space reloc/`BASE_REG`/`OP_SET_BASE` 绑定、C mock backend/CommandRing 0-ULP 在 Phase 4 起为硬门禁**；当前 bitstream↔当前 package 仅按 `feature_mask`/`required_features`/`hw_geometry` 配对并确定性拒绝不匹配，不保留旧 bitstream/旧 package 兼容测试）；`test/test_context_concurrency.py` 归 Phase 5（Phase 2 仅冻结 `litenpu_context_t` typedef/API shape 与 ADR-0007 矩阵并通过 public header 编译测试）。三者均须进入 §5.5 `V-HW-FINAL`（仅 Phase 8）的抽检清单——reloc 地址无关性是"同一 bitstream 跑多模型"成立的前提，context 隔离是 batch/async 正确性的前提。
- 〔增补 A-20/A-21/A-22；E-07 修订〕`test/test_plan_schedule.py`、`test/test_hw_geometry_fingerprint.py`、`test/test_step_kind_coverage.py` 归 Phase 3A（骨架）；`test_plan_schedule.py` 与覆盖率矩阵在 **Phase 4 起升级为硬门禁**（覆盖率矩阵是 §2 约束 13 的唯一放行证据）；**`test_plan_schedule.py` 仅验证静态/顺序/mock 等价与冲突闭包/负向，不验证也不宣称硬件并行/重叠**；`test_tile_pipeline.py` 仅 schema/负向（含 active `COMPUTE_HW` loop 要求 `TILE` `lag=0` stage、零 stage/无 `TILE` `lag=0` 拒绝为 `LITENPU_ERR_BAD_PLAN` schema-first）+ mockplan-only 数值/顺序契约（显式标注 `mock_only=True`/`hardware_overlap_measured=False`，不是合法硬件执行语义），ABI v3 `pipe_depth>0` 确定性拒绝为负向门禁。三者进入 `V-HW-FINAL`（仅 Phase 8，E-01）抽检：板级换 bitstream 的几何指纹拒绝、真实 HWTileDesc/reloc/顺序执行 0-ULP 与 H1-H3 能力路径；**删除“重叠派发在真实硬件上的 0-ULP”表述（冻结 ABI v3 无硬件重叠可验）**；Phase 8 前仅 mock/host/仿真证据。
- 〔增补 A-14；E-07 修订〕A-06 的裸机静态池容量算式与最坏用例由 `IMP-RT` 在 Phase 5 交付，结论写入本表"plan 常驻字节数"一行的目标说明；Phase 5/7 的调度器/驻留/准入/BO pin/取消延迟指标与 Phase H1-H3 指标（§5.7 新增行）须在各阶段执行前填定数值目标，未填目标不可 PASS（A-08）。

---

## 附录 A. 〔增补 A-00〕评审增补索引（2026-12-16B）

> 检索：`grep -n "〔增补 A-" doc/20261216_litenpu_software_refactor_execution_plan.md`

| ID | 位置 | 类型 | 内容 | 评审依据 |
|---|---|---|---|---|
| A-00 | 文首、§0、本附录 | 约定 | 增补标记约定与索引 | 便于区分本次评审增补与既有正文 |
| A-01 | §0.2、Phase 2 出口、§5.2 | 阻塞项 / 门禁 | 权威文档在工作树被删、ADR `0005`–`0012` 未落盘；Phase 2/3 门禁无规范可引（**已由 E-05 解除，门禁保留**） | `git status` 显示 `doc/` 下 7 个已跟踪文档为 `D`，`doc/adr/` 目录不存在 |
| A-02 | §0.2 | 事实登记 | 已落地代码/工具侧事实（LOC、`PKG_ABI 5u`/`MIN 4u`、已存在工具与内部头）登记为评审基线与 §5.7 起点 | `wc -l`、`grep LITENPU_PKG_ABI_VERSION`、文件存在性逐项核对 |
| A-03 | §1.3.7、§5.2 | 定案 | capability/geometry 单一真源由"spec 生成 **或** regeneration-diff"定案为 **spec 生成**；**E-03：`spec/` + `tools/gen_contracts.py --check` + tamper 测试定为 Phase 2 出口交付物** | 冻结条款中出现二选一等于未冻结 |
| A-04 | §1.3.13 | 修订 | legacy 硬删除保留在 Phase 4 之前，但加入 R1/R2 前置门禁；**E-01：R2 板级前置改为 R2-SIM 仿真生产路径 smoke；板级仅 Phase 8 `V-HW-FINAL`** | 原计划删除早于替代实现 |
| A-05 | §2.9 | 新约束 | 独立 oracle 冻结：`compiler/emulator.py`（numpy, 2576 行）+ `test/golden/` 不得并入共享 primitives，期望值不得由共享代码生成 | 删除 `software/src` 后仅剩一个独立实现，共享代码会掩盖公共模式错误 |
| A-06 | §2.10、§5.7 | 新约束 | plan/descriptor 资源预算与裸机静态池容量算式 | `tensors[]`/`steps[]` 为 bare-metal 新增常驻开销，原计划无任何上限 |
| A-07 | §2.11 | 新约束 | "删除 + 替代"型 PR 必须先有可执行替代路径与通过证据 | 禁止"先删后建" |
| A-08 | §2.12、Phase 6/7 出口、§5.7 | 新约束 | 性能/结构项必须有填定的数值目标，空目标 = 门禁未定义 | 原出口条件只写"改善"/"下降"，不可判定 |
| A-09 | Phase 2 出口、Phase 6 出口 | 移交 | partitioner 一致性判定从 Phase 2 移到 Phase 6 | partitioner 归一化在 Phase 6，Phase 2 不可能达成 |
| A-10 | Phase 3 标题/目标/出口、§4 引言 | 结构性修订 | Phase 3 拆为 3A（加法）/ 3B（删除），新增 **R1 最小垂直切片** | 原 Phase 3 删除替代物未建；`V-SIM-P3` 要求跑不存在的迁移路径 |
| A-11 | Phase 3B、Phase 5 目标、§4 引言 | 新增阶段 | 硬删除阶段 + R2 板级前置门禁 + 回滚语义例外；**E-01：R2 改为 R2-SIM 无板卡仿真生产路径 smoke，Phase 8 前不做板级测试；E-02：v4/v5 接受路径移除移至 Phase 4** | Phase 3 出口到 Phase 8 约 3–4 个月无硬件证据；"每阶段可独立回滚"对删除阶段不成立 |
| A-12 | Phase 4 目标 | 附加约束 | v6 发射与 oracle 独立性并行检查；v6 格式/loader 先合、executor 后合 | 单一 PR 同时改 ABI 与执行语义会使契约破坏点无法二分定位 |
| A-13 | §5.7 | 度量 | 性能/资源目标矩阵（含已观测基线：7/8 模块含 layout 逻辑、`runner.c` 5996 行） | 无度量则 Phase 5/6/7 出口无法判定 |
| A-14 | §5.8 | 命令 | R1 / R2 / oracle / golden / plan 预算 / 契约真源 的验证命令与交付物归属；**E-01：R2 命令改为 R2-SIM 无板卡仿真生产路径 smoke；E-03：`gen_contracts`/`spec/` Phase 2 出口已交付并全绿，其余 Phase 3A** | 让 A-05/A-06/A-10/A-11 的门禁可执行 |
| A-15 | §5.6 | 报告 | 阶段报告新增 5 项必填字段；**E-01：Phase 8 前无板卡不算偏离，仅 Phase 8 `V-HW-FINAL` 记录 `BLOCKED`** | 让上述门禁在报告层面可审计 |
| A-16 | §0.4 | 建议 | 文档三拆 + 任务表加 `task_id`/`status`（本次不执行） | 同一段叠三层 `superseded`，门禁无法机器化 |
| A-17 | §1.3.14、§1.1 补充、Phase 3A/4/5、§5.7–5.8 | 契约（新增第 14 条） | 地址无关 `HWTileDesc` 模板 + `lp_reloc_t` 重定位表；emitter 归 compiler，runtime 只做 patch 与解析校验 | 主流栈（TensorRT relocation list / IREE buffer binding）均以 reloc 解耦产物与地址；现文档 `grep reloc` 为 0，且 emitter 在 `IMP-RT` 会让 runtime 持有 model/layout 语义 |
| A-18 | §1.3.8 修订、Phase 3A/4/5、§5.8 | 契约（修订第 8 条） | v6 package 恰含 1 个 `ExecutionPlan`；`LITENPU_ERR_PLAN_COUNT`；shape bucket 走未来 `PLAN_DIRECTORY` | 单/多 plan 决定 section directory 形状，事后改即 ABI 破坏；原文档未定且 MF-14 仅说"不支持时诊断" |
| A-19 | §1.3.3 修订、Phase 2/5/6、§5.8 | 契约（修订第 3 条） | `slot` 公开为 `litenpu_context_t`（对齐 `IExecutionContext`/`InferRequest`）；context 间并发安全、context 内 in-order、同 context 并发返回 `BUSY`；`session` 降为稳定糖；**E-03：Phase 2 冻结公开 opaque typedef + ADR-0007 完整 API shape/线程安全矩阵（行为 Phase 5）** | 并发单元无公开命名与仲裁规则，adapter 需二次翻译；主流栈以 execution context 为并发单元且无显式 stream |
| A-20 | §1.3.12、§2.13–14、Phase 3A/5、§5.7–5.8 | 契约（修订第 12 条） | `lp_step_t` 增 `engine_id` 与静态 `waits_on[]`（提交顺序 = 数组顺序，部分序派发，禁动态调度） | `steps[]` 原为扁平有序 + 仅 `SYNC_RANGE`，无 engine/barrier/DAG 概念；硬件有对等子引擎 + CommandRing 自动派发，串行 plan 拿不到 MF-16/17/22 的时间收益 |
| A-21 | §1.3.8/12/14、§1.1 第 8 条、Phase 3A/4、§5.7 | 契约（修订第 8/12/14 条） | plan 定为 tile 级（runtime 只 patch/fire）；package header 增 `hw_geometry` 指纹与逐字段校验（复用 `HW_CAPS_MISMATCH`） | "runtime 不推导 geometry"与"emitter lower 到 HWTileDesc"不可并存（tile 数是 geometry）；本条修订前 `grep TILE_M` 为 0，换 TILE_M 的 bitstream 会静默算错 |
| A-22 | §1.3.4/8/12、§2.13、Phase 4/5、§5.8 | 契约（三处小增） | (a) `source_op_index`/name 定位；(b) `lp_step_kind_t` 闭合 + 覆盖率矩阵；(c) model load 设备内存准入 | 事后加字段要改 section 布局；`lp_step_kind_t` 列表以"等"结尾 = 未闭合；多模型驻留无准入检查 |
| A-23 | §1.3.12 修订、§2.15、Phase 3A/4/5、§5.7–5.8 | **修正 A-20 的错误规则** | `lp_step_t.access[]`（与 `bo_slot` 同空间）；`waits_on` 由 RAW/WAR/WAW 区间冲突**推导**；validator 独立复核冲突闭包；`engine_id` 仅资源互斥 | A-20 原文"engine 不冲突即可重叠"不成立——引擎互斥与内存冒险无关，重叠会静默损坏数据；主流（IREE/XLA）均由 buffer 冲突推导 barrier |
| A-24 | §1.3.12、§2.15、Phase 3A/4/5、§5.7–5.8 | 契约（修订第 12 条） | `tile_loop{tile_count, pipe_depth, stages[]{engine_id, lag, access[]}}`：声明式不展开，compiler 定深度、runtime 机械轮转 | step 级部分序只能表达跨层重叠；主要吞吐来自 tile 循环内双缓冲，而原 schema 无任何表示（"双缓冲"只出现在任务描述里） |
| A-25 | §0.5 | 治理 | §1.3 冻结声明：此后契约只经 ADR 修订，本文件不再追加契约条文 | 25 条增补 / 775+ 行已过边际收益点；继续追加的成本高于收益，变更应转入 ADR + 理由记录 |

### A.1 〔执行澄清 E-00〕2026-12-16C 记录（A-25 允许的阶段任务/门禁措辞调整；§1.3 契约语义未改写）

| ID | 位置 | 类型 | 内容 | 关联 ADR/门禁 |
|---|---|---|---|---|
| E-01 | Phase 3/3B/5/8、§4 引言、§5.5/§5.6/§5.8、A-04/A-10/A-11/A-14/A-15 | 门禁/时点 | Phase 8 前不做任何板级测试；板级 smoke/0-ULP 仅 Phase 8 `V-HW-FINAL`；原 R2 板级前置门禁由无板卡依赖的 R2-SIM 仿真/主机生产路径 smoke（R1 + fast sim/host 0-ULP）取代；Phase 3B 回滚复跑 R1+R2-SIM；Phase 8 无板卡仍 `BLOCKED` | ADR-0012 revised；Phase 8 `V-HW-FINAL` |
| E-02 | Phase 2/3/3A/3B/4/5/8、§5.2/§5.8、约束 8 | 阶段边界 | Phase 3B 删除 legacy LXSL/`software/src`/旧 headers/URI aliases/legacy harness paths（保留 boot ROM + `litenpu_abi.h`/`litenpu_hal.h`）；package ABI v4/v5 接受路径移除 + v6-only parser/emitter 切换在 Phase 4 随完整 v6 compiler+loader 落地，Phase 4 出口要求 v4/v5/未知版本端到端 clean-reject 负向测试；Phase 3B 不删除 v4/v5 接受路径；目标 Phase 8 前达成 v6-only | ADR-0010/0011/0012 revised；Phase 4 硬门禁 |
| E-03 | Phase 2 目标/任务/出口、§5.2/§5.8、A-03/A-19 | Phase 2 出口交付 | Phase 2 冻结公开 opaque `litenpu_context_t` typedef + ADR-0007 完整 API shape/thread-safety matrix（行为 Phase 5；Phase 2 尚无公开 context 函数）；A-03 单一真源 `spec/` + `tools/gen_contracts.py --check` + tamper 反向测试为 Phase 2 出口交付物；`compiler/diagnostics.py` 按 ADR-0010 将派生 ratio 从序列化输出移除并在 `from_dict` 拒绝。**当前状态**：ADR 0005–0012/header split/contract modules（含 fused-LUT/geometry edge 修复）/公开 `litenpu_context_t` typedef/`spec`+generator+生成头（`--check` 通过）/diagnostics ratio 对齐/`test/test_abi_compat.py`（10/10 通过：含 A-03 tamper 反向测试、header/ABI、context typedef、symbol export、v5 package/corruption）/`test/test_capability_matrix.py`（10/10 通过：geometry/capabilities/diagnostics/spec/boundaries）均已落盘并全绿（combined 20/20）；Phase 2 契约测试已全绿，出口仅剩验证/文档门禁复核；v6 schema/validator + v4/v5 clean-reject 负向测试等为 Phase 3A、v6-only 切换为 Phase 4 | ADR-0003/0005/0007/0010；Phase 2 出口 |
| E-04 | Phase 2/3A/4、§5.2、A-19 | 测试口径 | Phase 2 保留当前 v5 baseline/ABI/corruption 测试；v6 schema/validator + v4/v5 clean-reject 负向测试（无 v4/v5 接受 fixture）属 Phase 3A；实际 v6-only 切换属 Phase 4 | Phase 2/3A/4 门禁 |
| E-05 | §0.2、Phase 2 出口、§5.2 | 阻塞项状态 | B1 已解除：已逐项恢复已跟踪文档（`doc/ARCHITECTURE.md`/`doc/COMPATIBILITY.md`/`doc/PRODUCTION_INVENTORY.md`/`doc/adr/0000`–`0004`），落盘 ADR 0005–0012，计划文件备份保留未覆盖；Phase 2 出口文档门禁（ADR 0005–0012 存在、已跟踪权威文档无 `D` 状态）保留 | ADR-0003/0012；Phase 2 出口 |
| E-06 | 全文/Phase 2 状态 | 事实登记 | Phase 2 当前树：公开/internal header split、公开 `litenpu_context_t` typedef、`compiler/{geometry,capabilities,diagnostics}.py` 契约模块（含 fused-LUT/geometry edge 修复）存在；`spec`+generator+生成头与 diagnostics ratio 对齐完成，`test_abi_compat.py` 10/10 + `test_capability_matrix.py` 10/10 全绿（20/20）；package ABI 当前 v5（v4/v5 接受至 Phase 4 切换）；legacy LXSL/`software/src`/firmware/旧 aliases 仍在直到 Phase 3B；mock 仅 opt-in；`software/pcie_boot_rom/` 保留；无 RTL 修改 | 当前状态基线 |
| E-07 | §0、Phase 3A/3B/4/5/7/8、§5.2/5.6/5.7/5.8、A.1 | 审计纠偏/门禁调整（契约语义经修订 ADR-0011/0013） | 接受调度器/重叠审计：ABI v3 单核单 in-order CommandRing/单 TileEngine/互斥子引擎/仅 K-loop ping-pong/多核独立；无单核 step/tile 重叠；`engine_id` 仅资源分类、`waits_on`/`access[]` 静态安全、ABI v3 `pipe_depth>0` capability-gated 拒绝、“重叠率”改名静态潜在诊断非门禁、mockplan waves/多 TILE stage 非硬件证据、多核/软件调度器有效；Phase 3A 当前工作树已落盘真实 HWTileDesc/reloc/BASE_REG/OP_SET_BASE 对齐（LPT1 不作硬件模板）、tile_loop 校验/能力门禁、R1 串行 mockplan，并已通过独立 `V-STATIC-P3A`（PASS 零缺陷）与 `V-SIM-P3A`（PASS，161 tests/0 skips，R1/R2-SIM fresh 0-ULP 2 samples/24 bytes），随本 Phase 3A 提交纳入跟踪；Phase 4 移除 compute/DMA overlap 与 `pipe_depth>=2` 硬门禁并加真实 HWTileDesc C mock backend/CommandRing 0-ULP；Phase 5 加 ADR-0013 调度器/驻留/BO pin/串行 executor 与测试；Phase 7 kernel reloc/GRAPH_CREATE/OP_SET_BASE/NPU_BATCH_SPREAD/kernel-user 一致性；Phase 8 只验证实际 ABI v3 + H1-H3，不称硬件重叠；Phase 8 前无板卡 | 用户接受 `build/refactor/audit/scheduler_review/scheduler_overlap_review.md`；修订 ADR-0011/0013、ADR-0007/0008/0009；Phase 3A/4/5/7/8 门禁 |
| E-08 | §0、Phase H1/H2/H3、§4 引言、§5.2/5.6/5.7/5.8、Phase 8 | 有限 RTL 使能器授权/阶段新增（契约/例外经 ADR-0014 与修订 ADR-0001；兼容/回退语义由 E-09 clean-build 修订） | 用户显式批准将 HW-1（MF-05/06/08 部分字 byte-masked DMA2D/Copy/Write/Concat/Transpose + masked/unmasked output packer）、HW-2（MF-09/10/12 N/K/M tail masks/small-M/adaptive tile/W4 weight reuse/group overhead）、HW-3（MF-13 NormReduceEngine pipelining/multi-row/vectorized/internal overlap）合并进计划；在 Phase 7 后、Phase 8 前依次新增 Phase H1/H2/H3，每相 `Hn-DR` 设计评审/当前代能力/描述符/编码冻结（spec/`tools/gen_contracts.py` 单一真源，可修改/分配当前代 64B `HWTileDesc` 位/编码而不保留旧 reserved-bit 语义/旧 bitstream 行为；〔E-09〕无旧 bitstream/package 兼容、无旧编码 fallback，当前 feature 启用正向 + 能力缺失/不匹配确定性拒绝负向）、`IMP-RTL`/`IMP-COMP`/`IMP-RT`/`IMP-TEST` 分工、`V-STATIC-Hn`/`V-SIM-Hn`、独立可回滚提交（revert 当前树提交并 clean rebuild）、单样本定向 xsim + 0-ULP、§5.7 指标阶段前填定；不包含多引擎/多队列/step barrier/异步调度器/跨 tile 双缓冲 RTL；无板级测试直到 Phase 8 `V-HW-FINAL`（覆盖当前 ABI v3 执行语义 + H1-H3 生产路径） | ADR-0014（新）、ADR-0001 修订；Phase H1/H2/H3、Phase 8 `V-HW-FINAL` |
| E-09 | §0、Phase 3B/4/H1/H2/H3/8、§4 引言、§5.2/5.6/5.8、ADR-0001/0013/0014 与权威文档 | clean-build 策略（2026-12-16 用户裁定） | 用户裁定 clean-build 当前树唯一基线：不承担任何 pre-refactor 软件/package ABI v4/v5/旧 bitstream/旧编码/旧 descriptor/旧 URI/legacy 路径兼容义务；不保留兼容接受 fixture/旧 reader/fallback；旧版本/未知版本/不支持特性确定性拒绝（`LITENPU_ERR_BAD_ABI`/`LITENPU_ERR_HW_CAPS_MISMATCH`/`LITENPU_ERR_UNSUPPORTED_OP`/`LITENPU_ERR_BAD_PLAN` 等），保留 robustness clean-reject 负向测试；`feature_mask`/`required_features`/`hw_geometry` 仅保证当前 clean-build bitstream↔当前 package 配对与当前构建特性选择/契约门控，不匹配确定性拒绝，不是旧兼容机制；Phase 3B 在 A-07 替代路径/验证 green 前提下尽可能激进删除 legacy-only 代码/测试/fixture/兼容 shim/baseline 例外/helper/alias/firmware/harness 路径与过时兼容文档；v4/v5 接受路径移除+v6-only 切换仍在 Phase 4；H1-H3 不要求旧 bitstream/旧 package 兼容/旧编码 fallback/旧 RTL/descriptor 行为保持，可在 Hn-DR 冻结当前代 64B `HWTileDesc` 位/编码/版本化契约（保留当前 ABI v3 单 in-order CommandRing/TileEngine/互斥 mux 语义、无多引擎/异步调度器/跨 descriptor 重叠、真实 HWTileDesc/reloc/BASE_REG/OP_SET_BASE、0-ULP、单样本定向 xsim、Phase 8 前无板级测试）；回滚 = revert 当前树对应提交并 clean rebuild（不承诺旧 bitstream/package 仍可运行）；`software/pcie_boot_rom/` 与所需 `software/include/litenpu_abi.h`/`litenpu_hal.h` 保留为 production 资产 | 2026-12-16 用户 directive；Phase 3B/4/H1-H3/8 门禁；ADR-0001/0013/0014 与 ARCHITECTURE/COMPATIBILITY/PRODUCTION_INVENTORY 更新 |

- 〔增补 A-00〕**未纳入本次增补的评审意见**（需另行决策，故未写成条款）：(1) 直接按本文件执行的总工期估计偏重（8 阶段 / 13–20 周 / 双验证 agent，对"single-maintainer-friendly"库偏多），建议在 Phase 3A 的 R1 绿之后重新估一次剩余工期；(2) Phase 2 "13 条契约 / 10 个 ADR 先冻结"的顺序建议整体后移为"R1 先行、契约随后冻结"，A-10 已部分落地该建议，但尚未改动 §1.3 与 Phase 2 的条款顺序。
