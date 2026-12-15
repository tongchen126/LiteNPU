# LiteNPU 软件栈重构执行计划（分阶段 Agent 任务与验收编排）

- **Date**: 2026-12-16
- **Branch / Baseline**: `experimental`（审计基线 `bab8e47` "MF01-MF02 fixed not verified"、`910a8d0` profiling）
- **Status**: 执行计划文档；本文档本身不修改任何生产代码
- **参考材料**:
  - `doc/20261215_litenpu_software_refactor_plan.md`
  - `doc/20261215_litenpu_software_stack_topology.md`
  - `doc/20261215_multifamily-software-bottleneck-final-report.md`
  - `test/profiling/`、`test/model_matrix/`
- **说明**: `.gitignore` 已改为 scoped 规则：`doc/*` 仍忽略本地日期草稿，但显式反忽略 `doc/ARCHITECTURE.md`、`doc/COMPATIBILITY.md`、`doc/PRODUCTION_INVENTORY.md`、`doc/adr/**` 与本文档。其中 `doc/ARCHITECTURE.md`、`doc/PRODUCTION_INVENTORY.md`、本文档与 ADR `0000`–`0003` 已在提交 `899b0ec` 纳入 Git 跟踪；`doc/COMPATIBILITY.md` 与 `doc/adr/0004-backend-uri-policy.md` 是 Phase 1 新增文档，将在 Phase 1 提交中纳入跟踪；旧日期报告继续本地忽略。

---

## 1. 参考计划核验结论

### 1.1 架构适配性判断

参考计划的总体架构**适合作为 LiteNPU 的目标 NPU 软件栈主干**，以下决策保留：

1. 分层边界：`adapter/app -> public API (litenpu.h) -> runtime core -> backend/bus/kernel/bare-metal -> RTL`；compiler/packer 作为独立构建期工具链。
2. 编译期与运行期分离：compiler 冻结模型语义、layout/padding/weight/arena plan 与结构化 diagnostics；runtime 只执行冻结 plan，不重新推导 geometry。
3. 唯一稳定 public C API：adapter runtime 只依赖 `litenpu.h`；内部头不对外安装。
4. 统一 backend ops 与显式状态所有权：`device/model/session/runner/slot` 上下文、baked/stream descriptor 分离、per-slot 状态。
5. 单一规则来源：ABI/package/capability/geometry/HWFeature/UAPI 契约由 spec 或跨语言 contract tests 保证一致。
6. 旧栈清理与构建裁剪：**先隔离/标记 deprecated，再迁移依赖，最后删除**；保留 `software/pcie_boot_rom`。
7. 代码不改动 TileEngine/CommandRing/CSR RTL；只通过现有 descriptor/CSR 契约工作。

### 1.2 对参考计划的事实性纠偏与增补

以下条目来自只读审计，必须写入各阶段任务与验收标准：

1. **工作树与 MF 状态**
   - Phase 0 基线整理后：`build.sh`、`opencode1.json`、`test/profiling/reports/` 已按忽略规则处理；`test/onnx_models/manifest.json` 作为受跟踪的基线元数据在 Phase 0 提交中纳入（不再作为未跟踪生成物）；MF-03 草稿测试已移至 `build/refactor/drafts/test_v4_mf03_const_materialization.py` 移出 canonical discover。
   - MF-01 的 `desc_buf`/`stream_desc_buf` 分离已在 `bab8e47` 实现；`test/test_v4_mf01_runner_baking.py` 已跟踪；Phase 0 重点是独立验证与补边界覆盖。
   - MF-02 输入 prepack 已在 package ABI v5 中实现；`test/test_v4_mf02_input_prepack.py` 已跟踪。
   - MF-03 尚未实现：当前 package ABI 为 v5；未跟踪的 `test/test_v4_mf03_const_materialization.py`（1055 行）引用 9 个尚不存在的 ABI v6 符号，当前 import 即失败，并且会破坏 `unittest discover`。Phase 0 必须先隔离/移出该文件；Phase 3 按正式 ADR 重写并跟踪。
   - kernel 不编译 `litenpu_runner.c`/`litenpu_session.c`；kernel 只共享 `litenpu_bo.c`、`litenpu_scheduler.c`，其用户 descriptor 校验位于 `driver/kernel/core/npu_graph.c` 的独立 UAPI 路径。

2. **单体文件规模确实需要拆分**
   - `driver/common/`：`litenpu_runner.c` 5996 行、`litenpu_cpu_fallback.c` 4493 行、`litenpu_session.c` 3842 行、`litenpu_scheduler.c` 2922 行、`litenpu_cmd_builder.c` 2804 行、`litenpu_bo.c` 1499 行、`litenpu_weight_pack.c` 757 行、`litenpu_diag_core.c` 388 行，总约 23k 行。
   - `compiler/lowering.py` + `lowering_passes.py` 约 4k 行；`compiler/onnx_frontend/context.py` 约 2.1k 行。

3. **公开 API / 打包 / 头文件边界**
   - `driver/include/litenpu.h` 已基本为高层 API，但包含 `litenpu_linux_init()` 等平台入口以及 `_reserved_hooks/_reserved_pools` 字段；Phase 2 应移出/隔离平台入口并明确版本策略。
   - `driver/include/internal/` 缺少计划中的独立 `litenpu_package.h`、`litenpu_bo.h`、`litenpu_profile.h`；package ABI 结构与 helpers 目前在 `litenpu_hw_regs.h`，BO/device API 在 `litenpu_driver.h`。
   - `setup.py` 硬编码 packages/package_data，基线时仍包含 `litenpu.compiler.onnx_frontend`、`litenpu.test.baremetal_lxsl`、`driver/common/*.c`、`backends/*.c` 等；**Phase 1 已移除 `litenpu.test.baremetal_lxsl` 包及固件 package_data，并在 `litenpu.driver` package_data 中补齐 `sources.mk`**（由 `test/test_phase1_guardrails.py` 护栏测试校验）。`litenpu.deploy` 会安装 `legacy_lxsl.py` helper Python 文件，但 `firmware/legacy_lxsl/firmware/` 固件源不会打包。后续目录搬迁/legacy 隔离仍须同步更新并增加离线安装/导入检查。

4. **“纯 freestanding driver/common”存在实际边界泄漏**
   - `litenpu_session.c` 有 `#if defined(__linux__)` 下的 `getenv()`（读取 `LITENPU_DEVICE_URI`、`LITENPU_ALLOW_MOCK_FALLBACK`）。
   - `litenpu_bo.c` 有 `#if defined(LITENPU_LINK_LINUX_BACKENDS)` 弱符号 backend 注册钩子。
   - `tools/check_layers.py` 已实现 `driver/common` 弱符号/平台宏/`__linux__` 守卫检查并对现有泄漏记录窄基线例外，禁止新增；Phase 2/4 必须将其移入 backend/平台层或配置路径并删除对应基线例外。

5. **运行时 profile 需明确，不可强制全场景无 malloc/无锁**
   - `driver/common` 目前无 POSIX 头/无 malloc，但 Linux 端需要真实锁、分配器和阻塞等待 hooks。
   - 定义两个 profile：**bare-metal/static/no-malloc/single-thread** 与 **hosted/Linux（可注入 allocator/mutex/clock/wait hooks）**；静态池容量改为显式 allocator/pool 容量。

6. **Source list 重复位置修正**
   - `demo/pcie_linux/Makefile` 与 `demo/riscv_linux/Makefile` 不直接编译 common sources，它们委派 `driver/Makefile`。
   - 基线实际重复/硬编码列表：`driver/Makefile` 的 backend 列表、`demo/baremetal/Makefile`、`driver/kernel/Makefile`、`test/test_v4_*.py` 与 `test/profiling/*.py` 的 C 构建列表、`software/__init__.py` 源码列表、`test/baremetal_lxsl/firmware/Makefile`、`software/pcie_boot_rom/Makefile`、`setup.py`。**Phase 1 更新**：已新增 `driver/sources.mk` 并接入 `driver/Makefile`/`demo/baremetal/Makefile`/`driver/kernel/Makefile`，并加入 `setup.py` `litenpu.driver` package_data；legacy firmware Makefile 移至 `firmware/legacy_lxsl/firmware/Makefile`；helper 移至 `deploy/legacy_lxsl.py`；test/profiling 显式 test-only 列表仍保留待后续阶段迁移。

7. **Legacy LXSL 依赖比参考计划描述更深**
   - 基线时 `software/__init__.py` 在生产包内硬编码 `test/baremetal_lxsl/firmware` 并导出旧源码列表，`setup.py` 将 `litenpu.test.baremetal_lxsl` 打包；**Phase 1 已解除该生产包依赖**：固件迁移至 `firmware/legacy_lxsl/firmware/`，helper 移至 `deploy/legacy_lxsl.py`（`setup.py` 打包 `litenpu.deploy` 会安装该 helper Python 文件，但 `firmware/legacy_lxsl/firmware/` 固件源不打包），`setup.py` 不再打包 legacy test/firmware，`software/src` 标记 deprecated（保留至 Phase 4）。
   - `deploy/build_hw.py` 无条件 import/构建 scheduler firmware；`deploy/bundle.py` 自动构建或要求固件；`deploy/transport.py`、`bench/run_hw_test.py`、`bench/analyze_bottlenecks.py`、`bench/runners/runner.py`、`test/harness/backends.py`、`test/harness/cli.py` 均依赖 LXSL client/firmware。
   - `c_sw` 不仅依赖 `software/src` 的 `runtime.c`/`ops_cpu.c`/`loader.c`/`scheduler.c`/`hw_dispatch.c`/`litenpu_hal_sw.c`，`migen_sim`/`xsim` harness 与 `bench/runners/runner.py` 也编译 `software/src`（含 `litenpu_hal_litex.c`）。
   - `software/pcie_boot_rom` 依赖 `software/include/litenpu_abi.h` 与 `litenpu_hal.h`；这些头又重复 package ABI v5/LXSL 协议/`litenpu_hw_tile_desc_t`；`litenpu_hal_litex.c` 与 `pcie_boot_rom/main.c` 重复 CSR offsets。
   - Phase 1 必须先解除生产包对 `test/baremetal_lxsl` 的依赖，再迁移/隔离 legacy；不能直接删除 `software/src` 或 `software/include`。最终目录（`firmware/pcie_boot_rom` vs 保留 `software/pcie_boot_rom`）需 ADR 决策。

8. **Harness tier 与慢速仿真**
   - `test/harness/pipeline.py` 的 `ALL_TIERS = ir, emulator, c_sw, migen_sim, xsim, fpga`；**没有 `mock` tier**；mock 仅是 C backend（`backend_mock.c` + `mock_tile_exec.c`）与 host C 测试。
   - `--tiers all` 会展开包含 `migen_sim`，必须禁止用于大图/多样本；使用显式 tier 列表。
   - xsim 在 Vivado 工具缺失时静默 skip；`test_p1_2_pipeline` 无 xsim 时会回退 `migen_sim`；RISC-V GCC、ORT 库、平台模块缺失也会 skip。验收必须审查 skip 报告。
   - `test/model_matrix/run_matrix.py` 已排除 `migen_sim` 并限制 xsim 每行 1 样本，可作为 family smoke 标准入口。

9. **缺失的 helper/test 需新建**
   - Phase 0 已交付：`tools/check_layers.py`、`test/test_architecture_boundaries.py`、`test/test_perf_structures.py`、`tools/capture_baseline.py`、`tools/capture_structural_baseline.py`；仍在后续阶段规划中：`test/test_abi_compat.py`、`test/test_capability_matrix.py`、`tools/validate_package.py`、`tools/check_abi.py`、`test/profiling/compare_profile.py`（Phase 2/7）。
   - 旧 `test/profiling/families/*.py` 与 `test/profiling/reports/` 仍引用 MF-01 之前的旧行号/旧 `desc_buf` hybrid 结论，不作为已验证基线；Phase 0 基线由 `python3 tools/capture_baseline.py` 生成到 `build/refactor/baseline/baseline.json` 与 `build/refactor/baseline/structural_baseline.json`（compile-only 结构/家族指标，无 `migen.sim`）。

10. **硬件验证与路径卫生**
    - 基线时硬件验证 `deploy/build_hw.py`/`bundle.py`/`bench/run_hw_test.py`/`verify_harness.py --tiers ...,fpga` 强依赖 LXSL scheduler firmware 与 SFL 流程。**Phase 1 隔离结果**：legacy firmware 移至 `firmware/legacy_lxsl/firmware/`，helper 移至 `deploy/legacy_lxsl.py`，deploy/bench/harness 引用已显式标注 LEGACY/DEPRECATED 并保持过渡链路可用（见 `doc/COMPATIBILITY.md` 第 4 节）；后续需以重构后的生产路径替换最终硬件验收链路。
    - 未发现工作区绝对路径，但存在固定默认设备/系统路径（串口默认设备、sysfs PCI 根、工具库目录）；新代码/脚本/测试/文档禁止引入绝对路径。**Phase 1 已清理文档/帮助/注释与测试中的设备节点路径字面量并裁剪对应基线例外**；剩余固定运行时默认值在 Phase 6/7 改为环境变量或显式参数。`.env.local` 属本地忽略文件，不进入版本控制，也不作为脚本/文档依赖。
    - 所有构建/仿真产物写入相对 `build/`（建议 `build/refactor/...`）；禁止提交生成文件。

### 1.3 必须在 Phase 2 冻结、作为拆文件前置的契约

1. Public API 表面与版本策略（包含 async/batch/BO/raw quantized view/BO import/export）；`litenpu_linux_init()` 等平台入口移出公开头。
2. `litenpu_backend_ops_t` 完整语义：init/open/close、capability、alloc/free/import/export/map/unmap、range sync、submit/wait/fence/poll、cancel/reset、stats/error translation；显式 link-time registry；版本化 vtable/编译期契约。
3. device/model/session/runner/slot 的 owner、lifetime、线程安全矩阵、并发语义；batch/multi-step/async/slot/fence 的定义、顺序、超时、取消、错误传播、销毁时在途任务处理。
4. 三类分配器：runtime metadata pool、device/BO memory（对齐/DMA/cache/大小上限/OOM）、slot workspace suballocator；range sync/coherency 属于 backend 契约。
5. Descriptor/BO 生命周期：baked vs stream 分离、in-flight 引用计数/pin、destroy/timeout/cancel/reset 时的 orphan 处理；kernel 对用户 descriptor/BO 句柄/地址范围的校验与信任边界。
6. Kernel UAPI：版本/查询机制、结构 version/size、固定宽度、保留字段、32/64 位布局断言、用户/内核头一致快照；bus ops 仅 probe/map/irq/dma/transfer/reset/cache/MSI。
7. Compiler plan/IR/diagnostics schema 与 capability/geometry 单一规则表（机器可读 spec 生成或 regeneration-diff tests），覆盖 `common.py`/C headers/UAPI/packer 与 RTL 常量（RTL 只读对照）。
8. Package ABI v6 常量设计 ADR：建议带版本号 section 目录/TLV（offset/size/alignment/flags/hash），明确 CRC/越界/重叠校验、旧 reader 拒绝规则、v4/v5/v6 兼容矩阵；区分编译器常量折叠/零权重 GEMM 拒绝与用户合法全零权重。
9. 两个构建 profile（bare-metal static/no-malloc/single-thread；hosted/Linux 可注入 hooks）与头文件依赖规则。
10. 文档跟踪策略与 `firmware/` vs `software/pcie_boot_rom` 目录决策 ADR。

---

## 2. 全局硬性约束

1. **禁止慢速 Python `migen.sim` 大图/多样本**：大/中规模、多分布、多样本只用 `ir/emulator/c_sw` 与 C mock backend 测试；RTL 证据用单样本定向 `xsim`；最终板级验证用 FPGA。禁止 `--tiers all`；仅在单测中使用小规模 Migen 仿真。
2. **禁止硬编码绝对路径**：所有新增/修改代码、脚本、测试、文档使用既有环境变量（`LITENPU_BUILD_DIR`、`LITEX_ENV_VIVADO`、`XILINX_VIVADO`、`CC`、`CXX`、`AR`、`PYTHON_BIN`、`LITENPU_SYSFS_PCI_ROOT`、`LITENPU_ORT_LIB`、`LITENPU_ALLOW_MOCK_FALLBACK`、`LITENPU_JTAG_CABLE`、`UART_PORT`、`UART_BAUD` 等）、`env.sh` helpers、`shutil.which` 与相对 `build/`。禁止新增固定设备/系统/工作区路径默认值；已有固定路径默认值在相关 Phase 清理为显式参数或环境变量。
3. **RTL 冻结**：不修改 `core/`、`soc/integration.py`、TileEngine、CommandRing 描述符布局、CSR 地址/字段。除非用户明确批准，任何触及这些文件的 PR 均验收失败；MF-04/05/06/08/09/10/12/13 仅做软件侧诊断/metadata/handoff。
4. **所有生成物写入相对 `build/`**（建议 `build/refactor/...`）；不污染源码树，不提交生成 `.onnx`/`.bin`/日志/Vivado 产物。
5. **一 PR 一类事**：搬迁/拆文件 PR 不改行为；行为/性能修复 PR 不同时大搬家；ABI v6 独立 PR；每 PR 带对应测试与结构指标前后对比。
6. **验证 agent 独立**：实现者不得担任同阶段验证者；验证 agent 只读；发现问题必须路由给实现/修复 agent，修复后重新验收直到零错误；不得删测试、放宽断言或静默 skip 关闭缺陷。
7. **硬件安全**：默认仅易失 SRAM 加载（`--load`），禁止未经明确要求写 SPI flash（`--flash`）；硬件测试严格串行，禁止并发访问同一 JTAG/串口。
8. **兼容性**：保留旧 package/旧 bitstream fallback 测试；public API/package/UAPI/backend 各自版本化并维护兼容矩阵；opensource 安装可验证（无本地机器路径依赖）。

---

## 3. Agent 角色与验收闭环

### 3.1 Agent 角色表

| Agent ID | 职责 |
|---|---|
| `ORCH` | Orchestrator：拆分/派发任务、冻结候选 commit、汇总验证、路由缺陷、阶段门禁；不直接改代码 |
| `IMP-BUILD` | 构建、source manifest、`setup.py`/打包、目录/文档/legacy 清理、路径卫生 |
| `IMP-ARCH` | 架构契约、public/internal 头、ABI/package/UAPI/capability spec、ADR/文档 |
| `IMP-COMP` | compiler frontend/pass pipeline、geometry/capabilities、diagnostics、packer |
| `IMP-RT` | `driver/common` runtime core（device/model/session/runner/slot/BO/cmd/fallback/weight pack/profile） |
| `IMP-ADP` | ONNX Runtime / ExecuTorch runtime adapter 与 partitioner |
| `IMP-PLAT` | Linux backend、kernel core/bus、UAPI、bare-metal backend/main、firmware 兼容 |
| `IMP-TEST` | test harness、回归测试、profiling/CI/结构指标工具、测试 fixture |
| `V-STATIC-Pn` | 第 n 阶段静态代码验收 agent（只读，逐 diff/逐文件正确性/有效性/逻辑检查） |
| `V-SIM-Pn` | 第 n 阶段仿真/主机测试验收 agent（只读，执行快速测试矩阵并审查 skip） |
| `V-HW-FINAL` | 最终硬件验收 agent（Phase 7 执行板级测试，也负责硬件缺陷复验） |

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
5. 阶段报告必须由 `V-STATIC-Pn` 与 `V-SIM-Pn` 同时 PASS 后，`ORCH` 才能进入下一阶段。Phase 7 增加 `V-HW-FINAL`，其结果必须为 PASS（无板卡/无工具时只能 `BLOCKED`，不能视作通过）。

---

## 4. 分阶段执行计划

> Phase 3 与 Phase 4 可在 Phase 2 契约冻结后并行推进，但 ABI v6/loader 改动作为独立 PR 串行合并。每阶段可独立回滚。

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

**目标**: 降低生产代码/构建面，先解耦依赖再隔离旧栈，保持过渡期硬件验证可用。

**结构实现结果（已落地，按当前仓库状态核对）**:
- Backend 策略（ADR-0004）: Linux 生产仅保留 `driver/backends/backend_npu_dev.c`（`npu://`、`npu_dev://`、`npu://<index/BDF>`）；`driver/backends/backend_linux_uio.c`（`uio://`/`linux_uio://`/`devmem://`）与 `driver/backends/backend_pcie.c`（`pcie://`/`pcie_linux://`）已**直接删除**（非可选开关），其注册/工厂声明/weak hooks/自动探测项/帮助文案同步移除；裸机 `backend_baremetal.c` 保留，规范 URI `baremetal://`，`soc://`/`litex://` 作为别名在 `driver/common/litenpu_bo.c` 汇聚到同一 ops 表；`backend_mock.c` + `mock_tile_exec.c` 仅测试/bench 通过 `LITENPU_ENABLE_MOCK_BACKEND=1` 显式编译并注册，默认生产库不包含、不注册 `mock://`。
- Source manifest: `driver/sources.mk` 已新增并作为 common/backend/kernel shared 源列表的唯一 manifest；`driver/Makefile`、`demo/baremetal/Makefile`、`driver/kernel/Makefile` 已 include 消费；`demo/pcie_linux/Makefile` 将其列为 driver 依赖并继续委派 `driver/Makefile`；`setup.py` 的 `litenpu.driver` package_data 已包含 `sources.mk` 并有护栏测试。`driver/Makefile` 已使用按模式分离的对象目录（`obj`/`obj_mock`）与模式 stamp，保证同一 `OUT_DIR` 不 `clean` 切换 `LITENPU_ENABLE_MOCK_BACKEND` 时 `.a/.so` 与 `linux_backends_init.o` 均匹配当前模式。test/profiling C 构建列表仍保留显式 test-only 列表，待后续迁移。
- Legacy LXSL 隔离: 固件从 `test/baremetal_lxsl/firmware/` 迁移到 `firmware/legacy_lxsl/firmware/`（旧 `test/baremetal_lxsl/` 已移除）；构建 helper 从 `software/__init__.py` 迁移到 `deploy/legacy_lxsl.py`（`setup.py` 打包 `litenpu.deploy`，helper Python 文件随包安装，但 `firmware/legacy_lxsl/firmware/` 固件源不打包），`firmware/legacy_lxsl/__init__.py` 为过渡 shim；`software/__init__.py` 不再导出 firmware builder/dir，`setup.py` 不再打包 `litenpu.test.baremetal_lxsl` 及其固件；`software/src` 已标记 deprecated，保留至 Phase 4 迁移完成；`deploy/build_hw.py`、`deploy/bundle.py`、`deploy/transport.py`、`bench/analyze_bottlenecks.py`、`test/harness/backends.py`、`test/harness/cli.py`、`test/harness/__init__.py`、`test/README.md` 已更新引用/LEGACY 标注，deploy/bench/harness 过渡路径记录于 `doc/COMPATIBILITY.md` 第 4 节；`software/pcie_boot_rom/` 及其依赖的 `software/include/` 头保留。
- 文档与打包: 新增 `doc/adr/0004-backend-uri-policy.md`、`doc/COMPATIBILITY.md`；更新 `doc/ARCHITECTURE.md`、`doc/PRODUCTION_INVENTORY.md` 与本节。`docs/api_software.md`、顶层 `README.md`、test/profiling 与 driver/demo 文档/帮助文案中已删除 backend/旧 URI 的遗留引用，Phase 1 测试/文档清理已收口；DTS 文档已统一为单个合并 `litex,npu` 节点；权威文档无绝对路径。
- Adapter/示例: `adapters/onnxruntime/litenpu_ort_custom_op.c`、`adapters/executorch/litenpu_et_backend.cpp`、`driver/tools/litenpu_diag.c`、`driver/common/litenpu_session.c`、`demo/README.md`、`demo/pcie_linux/*`、`demo/riscv_linux/*` 自动探测/帮助文案已更新为 `npu://`/`baremetal://`，mock 标注为 opt-in 测试构建；host POST `demo/app_common/post_host_main.c` 默认 URI 已改为生产安全的 `npu://`（帮助明确 `mock://` 需显式 `--uri mock://` 与 mock-enabled library）；`demo/zynq_linux/build.sh`/`demo/pcie_linux/build.sh` 已透传 `LITENPU_ENABLE_MOCK_BACKEND`；行为保持兼容。

| Agent | 任务（Phase 1 更新） | 交付物 |
|---|---|---|
| `IMP-BUILD` | 已解除 `software/__init__.py` 和 `setup.py` 对 `test/baremetal_lxsl/firmware` 的生产包依赖；固件隔离至 `firmware/legacy_lxsl/firmware/`，helper 移至 `deploy/legacy_lxsl.py`（`litenpu.deploy` 安装 helper Python 文件，但固件源不打包）；更新 deploy/bench/harness 引用并标注 LEGACY；标记 `software/src` deprecated（保留至 Phase 4）；保留 `software/pcie_boot_rom` 与 `software/include`；新增 `driver/sources.mk` 覆盖 driver/kernel/bare-metal 共享源列表并加入 `setup.py` `litenpu.driver` package_data；`driver/Makefile` 模式切换构建正确且由护栏测试覆盖；`setup.py`/`test/README.md`/权威文档/`docs/api_software.md`/`README.md` 已更新，遗留引用清理完成 | legacy 解耦与隔离、source manifest、打包/文档更新（已完成） |
| `IMP-PLAT` | 已使默认 Linux 构建仅含 `backend_npu_dev.c` + Linux platform glue；按 ADR-0004 删除 `backend_linux_uio.c`/`backend_pcie.c` 及注册/头声明/weak hooks；`backend_mock.c` 仅 `LITENPU_ENABLE_MOCK_BACKEND=1` 测试/bench 可见；裸机 `baremetal://` + `soc://`/`litex://` 别名汇聚同一 ops；注册集中在 `linux_backends_init.c`（完整 versioned registry 留 Phase 2） | 精简默认构建与显式 opt-in mock / 删除 legacy backend |
| `IMP-ADP` | 已更新 adapter/demo/driver/common 对自动探测列表、legacy URI 与 opt-in mock 的引用（行为不变）；host POST 默认 URI 改为生产安全 `npu://`；driver/help 设备节点路径文案清理完成 | 调用点更新 |
| `IMP-TEST` | 更新 harness/bench/deploy 引用与 `test/README.md` 文件地图/tier 说明；新增/完成 source-list 一致性检查、legacy 引用检查、构建变体/模式切换/打包资源护栏测试；已清理已删除 legacy backend/`test/baremetal_lxsl` 的旧测试引用；保留并验证过渡期硬件验证路径 | 测试与文档更新（清理完成） |
| `V-STATIC-P1` | 生产代码无 LXSL/旧调度器引用；`pcie_boot_rom` 保留且头依赖清晰；source manifest 唯一且与 Makefile/setup.py 一致；无绝对路径；无 RTL 修改 | 静态验收报告 |
| `V-SIM-P1` | 构建矩阵：默认/可选 Linux 用户态库、host mock/test 构建、bare-metal RV32 交叉编译检查、受影响 compiler/emulator/c_sw 0-ULP；记录 skip；不使用大图 `migen.sim` | 仿真验收报告 |

**出口条件**: 默认生产构建不含 LXSL/重复 scheduler/legacy backend；旧路径仅显式测试/legacy 开关使用；硬件验证过渡路径仍可用；所有目标可编译；文档明确 production/test/legacy 边界。上述测试/文档清理项已在本阶段清零。

---

### Phase 2 — 契约与状态所有权定稿（预计 1–2 周，拆文件硬前置）

**目标**: 定义边界/接口/语义，避免拆完仍耦合。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-ARCH` | public/internal 头拆分：`litenpu.h` 只保留稳定 API，移出/隔离 `litenpu_linux_init()`；新建/整理内部头 types/backend/package/session/runner/bo/cmd/scheduler/profile；只安装公开头；public header C/C++ 自包含编译测试；定义完整 `litenpu_backend_ops_t`（init/open/caps/alloc/free/import/export/map/unmap/sync_range/submit/wait/fence/cancel/reset/stats/error）与显式 link-time registry/vtable 版本；定义 device/model/session/runner/slot 上下文、所有权/生命周期/线程安全矩阵、descriptor 生命周期、allocator/pool 接口、session 并发语义；定义 kernel UAPI/版本/校验信任边界/bus ops；定义 package/plan/diagnostics schema 与独立版本兼容矩阵；建立单一 capability/geometry spec（machine-readable 或 regeneration-diff test，覆盖 `common.py`/C headers/UAPI/`software/include` boot ROM 头/RTL 常量只读对照）；编写 ADR（含 ABI v6 方向、descriptor ownership、backend registry、目录决策、`doc/` 跟踪） | 契约头/ADR/单一 spec 与测试 |
| `IMP-RT` | 添加 context/backend/pool/profile 接口骨架并保持行为不变；把 `litenpu_session.c` 的 `getenv()` 和 `litenpu_bo.c` 的弱符号注册钩子列入迁移清单；预留 `litenpu_profile.h` no-op 接口 | 行为无变化的接口骨架 |
| `IMP-COMP` | 暴露 `geometry.py`、`capabilities.py`、`diagnostics.py` 契约 API/schema 初版 | capability/diagnostics 契约 |
| `IMP-TEST` | 新建 `test_abi_compat.py`、`test_capability_matrix.py`、public header 编译测试、mock backend ops conformance 骨架、确定性 v4/v5/v6 package 兼容 fixture（测试内生成或小字节数组，不提交大 `.pkg.bin`）；更新架构边界检查（含 `getenv`/弱符号/平台宏规则） | 契约测试套件 |
| `V-STATIC-P2` | 检查公开 API 未泄漏内部结构/平台细节；ops/context 语义完整且无隐藏全局可变状态设计；ABI/capability 谓词一致；kernel 信任边界/UAPI 规则完整；无绝对路径；无 RTL 修改；ADR 覆盖 1.3 全部契约项 | 静态验收报告 |
| `V-SIM-P2` | 独立编译 public header（C/C++ 严格告警）、ABI/capability/契约测试、骨架构建、现有快速 0-ULP 回归确认行为未变；审查 skip | 仿真验收报告 |

**出口条件**: 1.3 全部契约有书面 ADR 与测试；public API 稳定；compiler/runtime/partitioner 对同一模型给出相同 capability/plan 判定；实现兼容且行为不变。

---

### Phase 3 — Compiler pass pipeline 重构与 compiler 软件 MF 修复（预计 2–3 周）

**目标**: 消除 compiler 边界/padding/常量/诊断隐性逻辑，修复纯软件 compiler MF。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-COMP` | 拆分 `lowering_passes.py`/`lowering.py`/`onnx_frontend/context.py` 为显式 pass pipeline（entry binding、layout、pad elimination、concat/slice、transpose、weight plan、arena plan、fallback diagnostics），每 pass 独立 IR 输入输出、`LoweringContext`/`PassDiagnostics`、无全局状态；统一 `geometry.py`/`capabilities.py` 并在编译期拒绝不支持组合；MF-02 prepack metadata/binding 完善；MF-07 strided/M=1/GLOBAL_*POOL planner、K-tail neutral `in_zp`、移除多余 pad_2d/im2col prepass；MF-08 软件侧 strided output contract；MF-11 arena 按实际有效行/stride 规划；MF-04/05/06/09/10/12 仅输出约束/metadata/诊断（不实现 RTL 新功能）；padded-op 统计分逻辑/有效行/N-K 口径；CLI 支持 `--strict-hw` 与 JSON diagnostics | 显式 pass pipeline、capability/geometry、诊断与 compiler MF 修复 |
| `IMP-RT` | MF-03：评审未跟踪实验测试；按 ADR 实现 ABI v6 常量 section 目录格式与 loader/runner/打包校验（CRC/越界/重叠/旧 reader 拒绝/v4/v5/v6 兼容/静态池统计）；区分编译器常量折叠/零权重 GEMM 拒绝与合法用户全零权重；ABI v6 独立 PR | MF-03/ABI v6 loader/runner、兼容与负向测试 |
| `IMP-BUILD` | 更新新 compiler 模块/目录的 `setup.py`/打包规则；确保 `litenpu.compiler` 公开 API 可安装导入 | 打包更新 |
| `IMP-TEST` | pass 单测、diagnostics snapshot、capability matrix、family smoke（`test/model_matrix/run_matrix.py --tiers ir,emulator,c_sw`）、MF-02/03/07/11 模型级 0-ULP、损坏包/ABI 兼容测试、结构指标对比 P0 baseline | 测试与指标报告 |
| `V-STATIC-P3` | 检查 pass 边界/无全局状态；审核 geometry/planner/arena/footer/CRC/version 逻辑；检查诊断准确性；compiler 不依赖 runtime/adapters/RTL；v4/v5/v6 兼容规则；无绝对路径；无 RTL 修改 | 静态验收报告 |
| `V-SIM-P3` | 运行 pass 单测、emulator/c_sw 0-ULP、family smoke、v4/v5/v6 及损坏包测试、`--strict-hw` CLI、结构指标 diff；仅当确实触及 HW 描述符契约时做单样本定向 xsim；禁止慢速大图 `migen.sim`；审查 skip | 仿真验收报告 |

**出口条件**: compiler 模块依赖规则通过；MF-02/03/07/11 及软件侧 enabler 诊断测试通过；旧 package/旧 bitstream 兼容通过；快速 0-ULP 全绿。

---

### Phase 4 — Runtime core 拆分与 runtime 软件 MF 修复（预计 3–4 周）

**目标**: 把 `driver/common` 变为上下文清晰、可并发演进的 runtime core，并完成 runtime 性能修复。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-RT` | 拆分 `runner/session/cmd_builder/cpu_fallback/bo/scheduler/weight_pack/diag` 为清晰模块与内部头；落地 device/model/session/runner/slot 上下文与所有权；baked/stream descriptor 全路径分离（static/heap/mock/kernel 相关路径分别验证）；静态池改 allocator/pool 接口；移除业务代码 `g_static_*`/`preferred_core` 等隐藏全局状态、`getenv()`、弱符号注册与散落 `#ifdef LITENPU_PROFILE_*`；实现 per-slot arena/BO/step/fence/stats；落地并发/取消/超时/销毁语义；MF-01 最终确认；MF-14 batch/async/multi-step per-slot 与 W>1 安全路径（不支持时显式诊断）；MF-15 def-use/liveness direct IO 判定；MF-16 `litenpu_bo_sync_range` 精确 dirty range 合并、跳过 unused onchip BO、减少 BO 数；MF-17 融合 blocked/vectorized layout+quant、去除 staging 双拷贝（保持混合 dtype INT32 tokens）；MF-11 runtime arena bounds 校验；MF-26 C W4 packer 与 compiler 规则 parity | 拆分后的 runtime core、上下文/池、MF-14/15/16/17/26 修复、profile hooks |
| `IMP-TEST` | slot/lifetime/concurrency/repeat/batch 0-ULP 测试；抽取/复用现有 sanitizer 构建 helper（ASAN/UBSAN/TSAN）；bare-metal 静态池 RV32 编译与 freestanding 符号检查；结构性能 gate `test_perf_structures.py`；profile phase counter 测试；完成 `c_sw`、`migen_sim`/`xsim` harness 与 `bench/runners/runner.py` 对 `software/src` 的迁移并验证 parity，确认无生产/测试依赖后再移除 deprecated `software/src` | 测试、sanitizer/RV32 检查、结构指标门禁、legacy 迁移 |
| `IMP-PLAT` | 适配 bare-metal/mock backend 的 pool、range-sync、fence/IRQ 接口；不改 RTL | backend 对齐变更 |
| `V-STATIC-P4` | 检查 runtime core 两 profile 约束（bare-metal 无 POSIX/malloc/平台宏；hosted 允许注入 hooks）；检查无隐藏全局状态、无新增 `getenv`/弱符号；检查 descriptor 所有权全路径无别名/无 orphan、MF-14/15/16/17 逻辑与 bounds、profile 默认无开销、内部头依赖边界；检查无 RTL 修改 | 静态验收报告 |
| `V-SIM-P4` | 全量快速 0-ULP（emulator/c_sw + host C mock backend tests）；重复/批次/并发/生命周期/负向测试；ASAN/UBSAN（可选 TSAN）主机构建；bare-metal RV32 编译；结构性能 gate 对比 P0 baseline；必要时单样本定向 xsim；审查 skip；禁止慢速大图 `migen.sim` | 仿真验收报告 + 指标对比 |

**出口条件**: 巨型文件拆分完成且模块边界清晰；MF-14/15/16/17/26 验证通过；结构指标相对 P0 改善；bare-metal/hosted 均通过；`c_sw` 等测试链路不再隐式依赖旧 LXSL 生产路径。

---

### Phase 5 — Adapter 薄化与 adapter 软件 MF 修复（预计 1–2 周）

**目标**: adapter 只做框架薄适配；IO/layout/quant/fallback 规则归统一 runtime/compiler 契约。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-ADP` | ORT/ET runtime 仅 include `litenpu.h`，移除内部头/CSR/ioctl 依赖；ET view 数组改 handle-owned/栈/线程局部固定缓冲，避免每次 execute 堆分配；按 Phase 2 线程模型减少锁定；对 pure-HW 支持路径使用现有 async/batch API；ORT `ep_partitioner.py` 与 ET `aot_partitioner.py` 统一查询 `compiler/capabilities.py` 公共规则；disabled/auto_cpu 模式下拆分 cluster 或给出明确诊断/策略，禁止静默整图 CPU；CORE_BASE Add/ReLU/Clip fusion predicate 与 compiler 一致；BO-backed/RAW quantized/INT32 透传；与 `IMP-RT` 协作融合 layout transpose + FP32 quant/dequant 到 session_io，减少 staging 双拷贝 | adapter 薄化、共享 capability、adapter MF 修复 |
| `IMP-RT` | 提供 session_io 融合与 BO view 支持的 runtime 侧接口 | runtime 配套改动 |
| `IMP-COMP` | 完成 partitioner 所需 capability 公共 API 与一致性测试 | capability API 更新 |
| `IMP-TEST` | ORT/ET host mock/partition 测试（disabled/auto_cpu/边界拆分）、adapter 并发/多 session/重复调用、真实/代理模型快速 0-ULP、copy pass/字节数/alloc 结构统计 | 测试与结构指标 |
| `V-STATIC-P5` | 检查 adapter 仅 public API、无内部头/CSR/UAPI；capability/fusion predicate 与 compiler 单一来源；无重复 layout/quant 逻辑；诊断行为正确；无绝对路径；无 RTL 修改 | 静态验收报告 |
| `V-SIM-P5` | 运行 adapter mock/partition/并发测试、0-ULP 快速回归、结构 copy/alloc 指标；审查 skip；禁止慢速大图 `migen.sim` | 仿真验收报告 |

**出口条件**: adapters runtime 无内部头依赖；MF-18/19/20/21 场景验证通过；无重复 layout/quant 实现；copy passes/alloc 次数下降；现有 ORT/ET 测试与 0-ULP 通过。

---

### Phase 6 — Kernel/backend/bare-metal 软件修复（预计 2–3 周）

**目标**: 厘清 kernel/backend/bus 与 bare-metal main 的边界、同步、提交开销并修复软件 MF。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-PLAT` | 拆分 `npu_queue.c` 的 submit/wait/irq/watchdog，明确 `npu_graph.c`/`npu_mem.c`/`npu_ops.c` 职责；kernel 仅共享最小 descriptor/校验契约（当前共享 `litenpu_bo.c`/`litenpu_scheduler.c` 需显式模块化/头边界），不引入 session/runner/compiler/adapter 依赖；`bus/npu_platform.c` 与 `bus/npu_pci.c` 只做 probe/map/irq/dma/h2c-c2h/reset/cache；`backend_npu_dev.c` 明确 BO/mmap/BO_SYNC/submit/wait/IRQ；MF-22 减少 per-step submit/wait/fence 分配、range BO_SYNC、group batch/多 step 提交（先测 IRQ/wake，不盲改 10ms fallback，对齐 SPREAD/GROUP_WAIT 语义）；MF-23 减少 per-BO ioctl/alloc/mmap/BO_SYNC、避免线性 binding 查找热路径、移除 per-batch heap alloc、减少 BO 数；MF-24 `backend_baremetal.c` range-aware D-cache/L2 维护、无 cache 时退化 fence、保持 L2>0 正确性；MF-25 `demo/baremetal/main.c` 对齐 batch frame stride/BO 大小、清理宽泛 L2 禁用策略、POST gate 可配置、明确多 IO 范围、保留 staged fallback 与 0-ULP、不引入 LXSL | kernel/backend/bus/bare-metal 修复与契约测试 |
| `IMP-ARCH` | 更新 kernel UAPI 快照、兼容矩阵、bus ops 契约与 `doc/COMPATIBILITY.md` 条目；明确用户/内核头一致性与 32/64 位布局断言 | UAPI/兼容文档 |
| `IMP-TEST` | 扩展 `litenpu_diag`/phase counters；host kernel harness、PCIe mock、range-sync/cache maintenance 测试；RV32 freestanding 编译检查；目标用户态构建检查；为板级 cache/L2/IRQ/DMA 项准备硬件验收脚本/清单 | 测试、诊断与硬件验收准备 |
| `V-STATIC-P6` | 检查 kernel core/bus/backend 边界与 UAPI 版本/布局；kernel 不依赖用户态 runtime/compiler/adapters；核验 MF-22/23/24/25 逻辑与错误处理；检查 `npu_graph.c` descriptor/BO/地址范围校验；检查 RTL/Tile/CommandRing/CSR 无修改；检查无绝对路径 | 静态验收报告 |
| `V-SIM-P6` | 运行 host kernel/backend contract 测试、range-sync/cache 单测、RV32 bare-metal 编译、Linux 用户态库与目标构建检查、既有快速 0-ULP；必要时单样本定向 xsim；板级 cache/L2/IRQ/DMA 项明确列入最终硬件验收覆盖；审查 skip；禁止慢速大图 `migen.sim` | 仿真验收报告 |

**出口条件**: kernel core/bus/backend 边界清晰；MF-22/23/24/25 主机与结构测试通过；Linux 用户态、bare-metal、目标构建不回归；板级相关项已列入最终硬件验收清单并可由生产路径验证。

---

### Phase 7 — Observability/CI/文档收尾与最终验收（预计 1–2 周）

**目标**: 防止复杂度回流，完成可复现文档/CI/工具与最终硬件验收。

| Agent | 任务 | 交付物 |
|---|---|---|
| `IMP-TEST` | 整理 `test/profiling/` 为正式可复用工具（文档/schema/family scripts/baseline compare）；对齐 `litenpu_profile.h` phase counters 与 `bench/profiler/` 字段；明确测量口径（c_sw 模拟周期、板级真实耗时、proxy shape）；清理剩余慢速 `migen.sim` 大扫描依赖与 `test/README.md` 文档漂移（补全遗漏测试/目录、Tier C 环境变量说明、禁止 `--tiers all`）；将架构边界、ABI 兼容、capability matrix、family/matrix smoke、结构性能 gate 纳入 canonical 测试/CI；增加可选 sanitizer/fault 测试计划 | 工具链、CI 门禁、基线对比报告 |
| `IMP-ARCH` | 完成 `doc/ARCHITECTURE.md`、`doc/adr/`、`doc/COMPATIBILITY.md`；归档旧报告并建立索引；更新 README 链接；输出 RTL enabler handoff（MF-04/05/06/08/09/10/12/13）；制定 deprecation/季度清理清单 | 完整文档与 handoff |
| `IMP-BUILD` | 最终清理 deprecated shim/旧脚本/未使用 Makefile 片段；确认生产树无 LXSL/重复 backend；更新 `setup.py`/`pyproject.toml`/安装规则并增加离线安装+导入检查（输出到相对 `build/`）；清理固定设备/系统路径默认值；确认新增文档被 Git 跟踪；全仓无硬编码绝对路径 | 清理与打包验证 |
| `V-STATIC-P7` | 全仓静态验收：架构边界全绿无非授权例外、无 adapter 越界 include、无生产 legacy 引用、public header/UAPI/ABI 快照一致、打包/安装规则与目录一致、文档跟踪有效、无绝对路径、无 RTL/Tile/CommandRing/CSR 修改、文档与实际一致 | 最终静态验收报告 |
| `V-SIM-P7` | 全量快速回归：canonical unittest（审查 skip）、`verify_harness.py` 显式 tier 快速矩阵、`test/model_matrix` SW 矩阵、架构/ABI/capability/结构性能/安装导入/sanitizer/负向测试；单样本定向 xsim 证据；禁止慢速大图 `migen.sim`；日志保存到 `build/refactor/verify/P7/` | 最终仿真验收报告 |
| `V-HW-FINAL` | 最终硬件验收 agent（负责硬件测试）：按下方流程在真实板卡上验证重构后的生产路径，覆盖代表性纯硬件模型、fallback、重复/批量/多 slot 0-ULP 对照 `GoldenTileEmulator`、phase counters/cycles；覆盖 Phase 6 的 cache/L2/IRQ/DMA/range-sync 板级项；记录 commit、bitstream、hw_manifest、模型/shape、环境变量与结果；无板卡/串口/JTAG/Vivado 时报告 `BLOCKED`，不得视作 PASS；缺陷路由修复后重新静态/仿真/硬件验收 | 最终硬件验收报告 |

**最终出口条件**: `V-STATIC-P7`、`V-SIM-P7`、`V-HW-FINAL` 全部 PASS；canonical 测试、架构边界、结构性能、family/matrix smoke 全绿；生产树无 legacy 残留；开源安装/导入验证通过；新维护者可仅通过 `doc/ARCHITECTURE.md` 理解生产路径、边界与测试方法；RTL Tile/CommandRing 未被修改。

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

### 5.3 快速软件 0-ULP 与 matrix smoke（禁止 `migen_sim`）

```sh
# SW 三层快速 sweep（micro/medium）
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

```sh
# 1) 快速 elaboration/打包检查（不跑 Vivado 综合）；如无现成 bitstream 再做完整构建并记录配置
python3 deploy/build_hw.py --target targets/xc7k70t_litenpu_baremetal.py \
  --features CNN --output-dir build/refactor/hw --no-compile-gateware

# 2) Bundle 预检（相对路径解析/manifest/模型输入校验）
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

# 4) Harness 多模型板级 0-ULP（严格串行，单进程）
python3 test/verify_harness.py --tiers ir,emulator,c_sw,fpga \
  --hw-dir build/refactor/hw --load \
  --port "${UART_PORT:?Set UART_PORT}" \
  --baud "${UART_BAUD:-115200}" \
  --scales micro,medium --distributions uniform,boundary \
  --work-dir build/refactor/verify/harness_fpga \
  --out-json build/refactor/verify/harness_fpga/fpga_report.json
```

- 目标平台可切换为 `targets/rk_xcku5p_litenpu_baremetal.py` 或 PCIe/Linux 目标；PCIe 流程先用 `deploy/pcie_reload.sh --bitstream build/refactor/hw/fpga.bit --dry-run` 预检，再执行易失加载。
- 注意：上述过渡期硬件流程依赖 `firmware/legacy_lxsl/firmware/` + `deploy/legacy_lxsl.py` 的 legacy LXSL scheduler firmware（`deploy/build_hw.py`/`bundle.py`/`test/harness` 已显式标注 LEGACY/DEPRECATED）；必须保持该过渡路径可用，或在 Phase 6/7 前完成新 bare-metal/driver 板级链路替换并验证 parity。最终 `V-HW-FINAL` 必须验证重构后的生产路径。

### 5.6 产物与验收报告规则

- 静态/仿真/硬件验收日志与 JSON 均写入 `build/refactor/verify/Pn/<agent>/...`；不提交生成物。
- 每个阶段报告包含：commit hash、环境变量/工具版本、执行命令、通过/失败/skip 统计、缺陷列表与修复复验记录、结构指标对比（相对 P0 baseline）。
- 任何 skip 必须列明原因；RTL 工具缺失、板卡缺失等不得伪装成 PASS。
