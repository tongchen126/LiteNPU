# LiteNPU Monitor (`litenpu_monitor`)

`litenpu_monitor` is the single-source, nvtop-like NPU telemetry monitor for PCIe and
RISC-V Linux hosts (`software/monitor/litenpu_monitor_main.c`, `MON_APP_VERSION` /
`--version` = `1.1.0`). It links against `liblitenpu.so` and uses only the public monitor API declared in
[`driver/include/litenpu_monitor.h`](../../driver/include/litenpu_monitor.h) (the seven
`litenpu_monitor_*` functions; included by `litenpu.h`). It reads `litenpu_monitor_get_hw_info()`
for per-device clock resolution (P2) and keeps rate computation, utilization history, clamping,
and presentation in the application. The API/telemetry contract is described in
[`docs/api_software.md`](../../docs/api_software.md) (§3.8 and §9); interpretation guidance is
in
[`docs/software_stack_profiling_and_rtl_duty.md`](../../docs/software_stack_profiling_and_rtl_duty.md)
(§9).

The app is built into `OUT_DIR` as `litenpu_monitor` by both `deploy/pcie_linux/Makefile`
(typically `build/demo_pcie_linux/litenpu_monitor`, alongside `litenpu_demo` and
`litenpu_post`) and `deploy/riscv_linux/Makefile` (typically
`build/demo_riscv_linux/litenpu_monitor`, alongside `litenpu_demo` and `litenpu_post`).

## Quick start

```sh
source env.sh

# Interactive TUI for one device (NPU clock auto-detected from hardware info; see Clock below)
./build/demo_pcie_linux/litenpu_monitor --uri npu://0

# Headless one-shot text snapshot (2 samples for delta-based rates/utilization)
./build/demo_pcie_linux/litenpu_monitor --uri npu://0 \
    --once --samples 2 --interval-ms 500

# Headless JSON (schema_version 2)
./build/demo_pcie_linux/litenpu_monitor --uri npu://0 \
    --json --samples 2 --interval-ms 500

# Optional explicit override for all devices (legacy hardware/fake clock or calibration)
./build/demo_pcie_linux/litenpu_monitor --uri npu://0 --npu-hz 100000000
```

Without `--once`, `--json`, `--samples`, or `--list`, a non-TTY stdout (stdin may also be
non-TTY) defaults to one plain-text snapshot. Exit codes: `0` success, `1` runtime failure (no
device opened, or telemetry unsupported on all devices in headless mode), `2` usage error.

## Options and environment

| Option | Behaviour |
|---|---|
| `--uri <URI>` | Device URI to open; repeatable up to 16 (`LITENPU_MONITOR_MAX_DEVICES`). If omitted, uses `LITENPU_DEVICE_URI` when set, otherwise enumerates all NPUs and falls back to trying `npu://0` if enumeration fails or is empty. `npu://N`, BDF, and explicit device suffixes follow normal library URI resolution. |
| `--interval-ms <N>` | Sampling/render period in ms: `1..60000`, default `500`; `100+` recommended for interactive use. |
| `--npu-hz <HZ>` | Explicit **global** NPU clock override in Hz for all opened devices (positive number; JSON `npu_hz_source: "cli"`). Resolution priority is `--npu-hz` (cli) > valid `LITENPU_NPU_HZ` (env) > per-device `litenpu_monitor_get_hw_info()` clock (`hw-info`, when `LITENPU_HW_INFO_FLAG_CLOCKS_VALID` is set and `npu_clk_hz > 0`) > `100000000` (100 MHz) assumed fallback marked `(assumed)` in text/TUI and `npu_hz_estimated: true` / `npu_hz_source: "assumed"` in JSON. Invalid `--npu-hz` is a usage error (exit 2). Passing `--npu-hz` suppresses env parsing and assumed-clock warnings. |
| `--once` | Non-interactive plain-text snapshot (no ANSI), then exit. `--samples N` and `--interval-ms` apply; only the final sample is printed. |
| `--json` | Non-interactive JSON output (`schema_version: 2`), then exit; same sampling semantics as `--once`. |
| `--samples <N>` | Headless-only sample count (`N >= 1`, default `1`). Waits `--interval-ms` between samples and prints only the final sample. Sample 1 has no previous sample (zero rates, `utilization_valid: false`); use `N >= 2` (e.g. `2` or `3`) for rates and utilization. Implies headless text unless `--json` is also given. |
| `--list` | List discovered NPU devices (one per line: URI, name, bus, PCI BDF when present) and exit. Enumeration error exits `1`; zero devices prints a notice to stderr and exits `0`. |
| `--sort <KEY>` | Process table sort key: `util` (default; tie-break memory desc, PID asc), `mem` (tie-break utilization desc, PID asc), `pid`, or `name` (tie-break PID asc). |
| `--no-color` | Disable SGR colors in the TUI; layout is preserved (dim/bold attributes may still be emitted). |
| `--ascii` | Use ASCII box drawing, bars (`[###---]`), sparklines, and trend levels (`_ . : - = + * #`) in the TUI and `--once`. Default is Unicode (`│─┌…`, `█`/`░`, block sparklines). |
| `-h`, `--help` | Print help and exit. |
| `--version` | Print `litenpu_monitor <version>` (currently `1.1.0`) and exit. |

Environment:

- `LITENPU_DEVICE_URI` — default device URI when `--uri` is not given.
- `LITENPU_NPU_HZ` — explicit global NPU clock override in Hz (all devices) when `--npu-hz`
  is not given; overrides hardware-info clocks (`npu_hz_source: "env"`). An invalid value
  warns and is ignored so auto-detection continues (hardware info, else assumed fallback).
  It is not required for normal operation.

**Clock resolution (P2):** each opened device resolves its clock independently with priority
`--npu-hz` (`cli`) > valid `LITENPU_NPU_HZ` (`env`) > hardware info from
`litenpu_monitor_get_hw_info()` (`hw-info`, cached at open, valid only when
`LITENPU_HW_INFO_FLAG_CLOCKS_VALID` is set and `npu_clk_hz > 0`) > `100000000` Hz assumed
fallback (`assumed`). P1's explicit/manual-only clock handling is superseded: normal production
devices with valid hardware-info clocks need neither `--npu-hz` nor `LITENPU_NPU_HZ`. `cli` and
`env` are global overrides applied to every opened device; without an override, mixed-clock
multi-device systems can use different `hw-info` clocks per device (or one device may fall back
to `assumed` while another uses `hw-info`). `litenpu_monitor_get_hw_info()` errors fall back to
an all-zero record without failing the open, so old kernels without `NPU_IOC_QUERY_HW_INFO`,
legacy bitstreams with `info_flags = 0`/`CLOCKS_VALID` clear or zero `npu_clk_hz`, and local or
mock backends without valid hardware-info clocks all use the per-device 100 MHz assumed fallback.

Clock warnings and presentation:

- An assumed-clock warning is emitted once per device on stderr at open only when that device
  has no explicit override and no valid hardware-info clock (it names the device URI and
  suggests `--npu-hz`/`LITENPU_NPU_HZ`); devices with valid `hw-info` or an override do not warn.
  Invalid `LITENPU_NPU_HZ` prints a separate startup warning, then auto-detection continues.
- Headless text (`--once`) prints the header clock when all devices agree, or
  `NPU clk per-device` when device clocks differ, plus a per-device
  `NPU clock: <hz> (<source>)` line.
- The TUI header right side shows the **selected device's** clock and source
  (`NPU <hz> (<source>)`) and selected-device `assumed`/`!clk` indicators; switching tabs
  switches the displayed clock/source. The `!clk` warning banner applies to the selected device.
- JSON schema `schema_version: 2` is unchanged and additive (P2): every device object carries
  authoritative `npu_hz`, `npu_hz_estimated`, and `npu_hz_source`; top-level `npu_hz` and
  `npu_hz_estimated` mirror the **first** device only for compatibility (the top-level object
  has no `npu_hz_source` key). Consumers rendering or analyzing multiple devices must read the
  per-device fields.

## Sampling and semantics

Each sample queries `litenpu_monitor_query()` and `litenpu_monitor_query_clients()` (count-only
then full-list allocation), and refreshes cached per-device info. The monitor filters its own PID
out of process rows; the library aggregates open fds by TGID, sums counters/memory/BO counts, and
sorts rows ascending by PID. If a client query fails, stale process rows are cleared and the
device reports the error. A failed telemetry query produces a per-device error string (JSON
`error`, text `Error:`, TUI error banner) and zeros that sample's rates/utilization.

Rates and utilization are deltas between consecutive device snapshots using the snapshot
`timestamp_ns` and each device's resolved `npu_hz`:

- Per-core `busy_pct = clamp(100 * Δbusy_cycles / (Δt_s * npu_hz), 0, 100)`.
- `overall_util_pct` = mean of clamped per-core utilization:
  `clamp(sum(clamped per-core busy_pct) / num_cores, 0, 100)` (shown as
  `Overall(avg/core)` / `Overall avg` and `sum ...` in TUI).
- `aggregate_util_pct` = sum of clamped per-core utilization:
  `clamp(sum(clamped per-core busy_pct), 0, 100 * num_cores)` (shown as
  `Aggregate(sum)` / `sum ...` in TUI).
- Values are clamped consistently in JSON, TUI, and headless text. `utilization_valid` is
  `false` (and utilization values are `0.0`) on the first sample and after a baseline reset.
- `clock_warning` / `!clk` is a **current-sample only, non-sticky** diagnostic: it is set when
  raw utilization exceeds 100% (any core raw >100% or raw mean >100%) and cleared on the next
  sample if raw values are in range. Displayed percentages are still clamped to 0..100 (per-core
  and overall) or 0..`N*100` (aggregate). It is not triggered merely because the clock is assumed;
  the banner text suggests checking `--npu-hz` / `LITENPU_NPU_HZ`.

**Baseline resets:** on the first sample, an invalid/non-increasing timestamp, a pause longer than
60 s, a change in `num_cores`, or a real cumulative counter decrease (`h2c_bytes`,
`c2h_bytes`, submitted/completed/failed jobs, or per-core `busy_cycles`/`completed_jobs`).
`reset_epoch` and `watchdog_resets` are diagnostic counters: changes in them alone do **not** reset
the utilization/rate baseline when the monotonic cumulative counters did not decrease. A reset
makes rates and utilization invalid/zero until the next sample; static PCIe capacity remains
available. In the TUI, `r` manually clears baselines and history (and immediately re-samples when
running).

**Process rows:** per-PID `util_pct` is the mean of clamped per-core utilization percentages over
`num_cores`, computed from each PID's cumulative `per_core_busy_cycles` deltas. A process seen for
the first time (or returning after disappearing from the client list) stores its raw
`per_core_busy_cycles` values as baseline but reports `util_pct: 0.0` and all-zero
`per_core_util_pct` for that sample; subsequent samples diff against the stored raw baseline. A
counter decrease clamps that process's delta to zero.

**PCIe link utilization:** for PCI-bus devices with valid per-lane link speed and width,

```text
pcie_link_capacity_bytes_per_s = pci_link_speed_mts * 1e6 / 8 * pci_link_width
```

This is the **raw full-duplex line rate per direction** in bytes/s; no 8b/10b or 128b/130b
encoding/payload overhead is deducted. `h2c_bytes_per_s` and `c2h_bytes_per_s` are the directional
rates; `pcie_bytes_per_s = h2c + c2h` (combined byte rate). `h2c_link_util_pct` and
`c2h_link_util_pct` each clamp `100 * directional_rate / capacity` to `0..100`;
`pcie_link_util_pct` is the legacy compatibility field defined as `max(h2c_link_util_pct,
c2h_link_util_pct)`. Over-cap rates (for example on a faster link than the reported sysfs speed)
are therefore clamped to `100.0`. Non-PCI devices or unknown link info report `null` for
capacity/utilization fields. History is kept for the last 120 samples for memory used %, overall
utilization, and separate H2C/C2H rates; TUI PCIe trend charts normalize both rate histories to
the same per-direction capacity.

## JSON schema `schema_version: 2`

Top-level keys (exact set):

| Key | Meaning |
|---|---|
| `schema_version` | `2` (P1 schema; P2 adds the per-device clock keys below without bumping the version). |
| `interval_ms` | Requested sampling/render interval. |
| `samples` | Number of samples taken (only the final sample is serialized). |
| `npu_hz` | Compatibility mirror of the **first** device's resolved clock (for multi-device output read the per-device `npu_hz`). |
| `npu_hz_estimated` | Compatibility mirror of the first device's estimated flag (`true` only when that device used the 100 MHz assumed fallback). No top-level `npu_hz_source` key is emitted. |
| `timestamp_ns` | Latest device snapshot timestamp (or monitor monotonic clock when unavailable). |
| `devices` | Array of per-device objects. |

Device object keys (exact set):

| Key | Meaning |
|---|---|
| `uri`, `name`, `pci_bdf`, `bus_type`, `dev_index`, `num_cores` | Identity and topology (`bus_type`: `"pci"`, `"platform"`, or `"unknown"`). |
| `npu_hz` | Per-device clock used for cycle-to-time conversion (authoritative). |
| `npu_hz_estimated` | `true` only when this device used the 100 MHz assumed fallback; `false` for `cli`, `env`, and `hw-info`. |
| `npu_hz_source` | Per-device clock provenance: `"cli"`, `"env"`, `"hw-info"`, or `"assumed"`. |
| `tile_m`, `tile_n`, `tile_k`, `mem_is_device_local` | Static geometry (`mem_is_device_local` is `0`/`1`). |
| `pci_link_speed_mts`, `pci_link_width`, `pci_max_link_speed_mts`, `pci_max_link_width` | Current and maximum sysfs/enriched PCIe link values (`0` when unknown). |
| `memory_total_bytes`, `memory_used_bytes`, `memory_free_bytes`, `memory_used_pct` | Memory snapshot; `memory_used_pct` is clamped `0..100`. |
| `h2c_bytes_per_s`, `c2h_bytes_per_s`, `pcie_bytes_per_s` | Delta rates in bytes/s (`0.0` when no valid delta). |
| `pcie_link_capacity_bytes_per_s` | Raw per-direction capacity in bytes/s, or `null` when not PCI/link unknown; remains available on warmup/reset when link info is valid. |
| `pcie_link_util_pct` | Legacy `max(h2c,c2h)` clamped `0..100`, or `null` when no capacity or no valid rate delta. |
| `h2c_link_util_pct`, `c2h_link_util_pct` | Directional utilization clamped `0..100`, or `null` when no capacity or no valid rate delta. |
| `h2c_total_bytes`, `c2h_total_bytes` | Cumulative byte counters from the snapshot. |
| `utilization_valid` | `false` on sample 1 / after baseline reset; `true` when utilization is computed. |
| `overall_util_pct` | Mean of clamped per-core utilization, `0..100` (`0.0` when invalid). |
| `aggregate_util_pct` | Sum of clamped per-core utilization, `0..num_cores*100` (`0.0` when invalid). |
| `clock_warning` | Current-sample non-sticky `!clk` diagnostic boolean. |
| `jobs` | Object: `submitted`, `completed`, `failed`, `active`, `peak_qdepth`, `watchdog_resets`. |
| `cores` | Array of `{"index", "busy_pct", "active_jobs", "in_flight_descs", "queued_descs", "completed_jobs", "watchdog_resets"}`; `busy_pct` is clamped `0..100`. |
| `processes` | Array of `{"pid", "comm", "open_fds", "memory_bytes", "memory_pct", "bo_count", "active_jobs", "util_pct", "per_core_util_pct", "submitted_jobs", "completed_jobs", "failed_jobs", "per_core_busy_cycles"}`. `util_pct` and `per_core_util_pct[]` are clamped `0..100`; `per_core_busy_cycles[]` are raw cumulative attributed cycles. |
| `error` | `null` on success or a device error string. |

## TUI layout, controls, and help

The interactive TUI takes over the terminal (alternate screen, hidden cursor, raw input) only
when both stdin and stdout are TTYs and no headless flag (`--once`/`--json`/`--samples`/`--list`)
is given. It restores the terminal and cursor on quit, Ctrl-C, or SIGTERM, and handles terminal
resizes (`SIGWINCH`). Default dimensions are `100x30` when the terminal size cannot be read;
supported compact layouts include `80x24`, `60x18`, and `56x18`. The minimum is `56x18`: below
that the screen shows `Terminal too small (min 56x18)` / `Resize or press q to quit.` instead of
panels.

Panels are **stacked full-width** in this order:

1. Header (title/device tabs) with right-side selected-device clock/source, interval/sample
   sequence, plus `PAUSED`, `(assumed)` (selected device only), and selected-device `!clk`
   indicators; an optional error or `!clk` warning banner sits immediately below the header.
   Switching tabs changes the displayed clock/source to the newly selected device.
2. **Memory** — full-width wide bar expanding to the panel width, percentage, Used/Free/Total,
   and a history sparkline when height permits (compact Used/Free/Total forms at narrow
   widths).
3. **PCIe** — link description, `Capacity <rate> per direction (raw line rate)`, H2C/C2H rows
   with rate and `% of raw link`, and **separate fixed-scale H2C/C2H trend line charts** from the
   120-sample rate histories normalized to per-direction capacity (or N/A / warming-up hints when
   capacity/valid rates are unavailable). At reduced heights the panel switches to compact inline
   rows/totals.
4. **NPU Utilization** — `Overall avg` (or `Overall` at narrow widths) wide bar up to 64 cells,
   percentage, optional `sum` aggregate, and sparkline; per-tile rows/grid with bars up to 48
   cells and compact metadata (`act`, `fl`, `rst`); multi-core layouts split tiles into 1–3
   columns when width/height require it (all cores remain reachable, e.g. 8 cores at `56x18`).
5. **Processes** — sorted table (PID, process, NPU%, per-tile columns when width permits, memory,
   MEM%, jobs); at small heights/widths it compacts to a top-process summary or drops optional
   columns.
6. Footer/status/help overlay.

Headless (`--once`) uses fixed bracketed bar widths of **48 cells for Memory, 60 cells for
Overall utilization, and 36 cells for each Tile** (including brackets); `--ascii` selects
`#`/`-` bars and ASCII boxes/trend levels, while default Unicode uses block glyphs.

Interactive keys (also shown in the `h`/`?` help overlay):

| Key | Action |
|---|---|
| `q` / Ctrl-C | Quit |
| `Tab`, `Shift-Tab` | Switch NPU tab (next/previous) |
| `Left` / `Right` | Switch NPU tab |
| `1..9` | Jump to NPU tab by index |
| `s` | Cycle process sort `util -> mem -> pid -> name` |
| `p` | Pause / resume sampling and updates |
| `r` | Reset rate/utilization baselines and history (re-samples if running) |
| `a` | Toggle Unicode / ASCII glyphs |
| `h` / `?` | Toggle help overlay |
| `Esc` | Close help overlay |

## Limitations and interpretation notes

- **Process attribution is best-effort.** Kernel P1 attribution advances a per-core monotonic
  watermark from fence wait/poll iterations, HW-fence drain, and closing-file release, crediting
  observed cycle deltas to the oldest pending non-closing HW-fence owner (monotonic `TOTAL_*` or
  legacy `PERF_*` accumulation both feed the cumulative cursor); repeated/group submits, group
  fences, and sub/group waits never double-credit, closing release discards touched cores only,
  and `QUERY_TELEMETRY`/`QUERY_CLIENTS` are pure reads with respect to attribution. When multiple clients run jobs
  concurrently on the same core, or jobs complete/drain without a wait/poll observation, cycles
  cannot be separated perfectly and may be attributed at the observation boundary or discarded.
  Per-process totals therefore remain ≤ the device/core cumulative busy totals and should be read
  as attribution estimates, not exact per-PID billing. First-seen process rows intentionally show
  zero utilization for one sample.
- **PCIe percentages are raw line-rate percentages.** Capacity is full-duplex raw line rate per
  direction (`speed_mts * 1e6 / 8 * width`); no 8b/10b or 128b/130b encoding or transaction-layer
  payload overhead is subtracted, so 100% is not achievable useful application bandwidth. The
  legacy `pcie_link_util_pct` is `max(h2c, c2h)`, not combined `pcie_bytes_per_s / capacity`.
  Values are clamped at 100%; if sysfs reports a link slower than actual traffic, clamping hides
  the excess in the percentage field (raw byte rates remain visible).
- **Estimated clock vs `!clk` (`clock_warning`).** `(assumed)`/`npu_hz_estimated:true`/
  `npu_hz_source:"assumed"` means that device had no `--npu-hz` or valid `LITENPU_NPU_HZ`
  override and no valid `litenpu_monitor_get_hw_info()` clock (`CLOCKS_VALID` set with
  `npu_clk_hz > 0`), so the P2 monitor used the 100 MHz fallback for that device (with a
  per-device stderr warning at open). It is a clock-provenance warning, not a utilization error.
  Legacy/old kernels, old bitstreams, or local/mock backends without valid hardware-info clocks
  hit this per-device fallback; production hardware with INFO ABI 1 + valid clocks uses
  `hw-info` automatically. `!clk`/`clock_warning` is a separate non-sticky current-sample
  diagnostic when raw utilization exceeds 100%, often caused by a wrong clock; it clears on the
  next sample. To correct legacy/fake hardware clocks, pass the actual NPU clock in Hz (for
  example from `csr.csv`/`hw_manifest.json` `npu_clk_freq`) via `--npu-hz` or `LITENPU_NPU_HZ`
  (both apply to all devices). `reset_epoch`/`watchdog_resets` diagnostic changes alone do not
  reset baselines; real cumulative counter decreases do.
- **Warmup and history.** A single sample (`--samples 1`) is always warmup for delta fields; use
  at least two samples. The TUI keeps only the last 120 samples per history buffer; `r` clears
  history. Terminal dimensions below `56x18` show the too-small fallback.
