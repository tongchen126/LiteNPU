#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unified CLI frontend (`CliLlmFrontend`) for LiteNPU LLM single-turn run & multi-turn chat.

Supports both `--backend {ort,genai}` and `--mode {auto,run,chat}` behind one
clean entrypoint while preserving strict backend isolation:
  * Importing this module NEVER imports `onnxruntime`, `onnxruntime_genai`,
    `fastapi`, `uvicorn`, `cv2`, `numpy`, or `onnx`.
  * Running `--backend ort` NEVER imports `onnxruntime_genai`.
  * Running `--backend genai` NEVER imports `onnxruntime`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

from litenpu.software.llm.backend.base import (
    OrtExecutionOptions,
    parse_cpu_affinity_spec,
    parse_ort_spin_flag,
)
from litenpu.software.llm.backend.registry import (
    create_runner,
    get_backend_spec,
    list_backends,
)
from litenpu.software.llm.common.streaming import (
    ThinkingStreamFilter,
    prefix_opens_thinking,
)
from litenpu.software.llm.common.telemetry import (
    _get_build_dir_stdlib,
    build_metrics_summary,
    collect_hw_fingerprint,
    resolve_custom_op_plugin_path,
    resolve_ep_plugin_path,
    resolve_liblitenpu_path,
    sanitize_telemetry_path,
)
from litenpu.software.llm.common.tokenizer import (
    DEFAULT_SYSTEM_PROMPT,
    image_unsupported_hint,
)
from litenpu.software.llm.frontend.base import BaseLlmFrontend
from litenpu.software.llm.frontend.chat_session import (
    BaseChatSession,
    ChatConfig,
    create_chat_session,
    handle_chat_command,
    print_turn_metrics,
)
from litenpu.software.llm.model.base import VALID_REASONING_EFFORTS
from litenpu.software.llm.model.registry import detect_model_adapter


DEFAULT_SINGLE_TURN_PROMPT = "Explain what an FPGA is in two simple sentences."


def _argparse_ort_spin_flag(value: str) -> bool:
    try:
        return parse_ort_spin_flag(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _resolve_plugin_path_or_none(
    plugin_arg: Path | None,
    *,
    bundle_dir: Path,
    required: bool,
) -> Path | None:
    if plugin_arg is not None:
        p = Path(plugin_arg)
        if not p.is_file():
            raise FileNotFoundError(f"ORT CustomOp plugin library not found: {p}")
        return p
    search_dirs = (bundle_dir, _get_build_dir_stdlib("live_hw_driver"))
    try:
        return resolve_custom_op_plugin_path(None, search_dirs=search_dirs)
    except FileNotFoundError:
        if required:
            raise
        return None


def _print_image_unsupported(backend: str, reason: str | None = None) -> None:
    detail = f": {reason}" if reason else ""
    print(
        f"[{backend}] 当前模型不支持图像输入 (unsupported){detail}. "
        "Image input requires a Qwen3.5 vision bundle (manifest vision_encoder_model, "
        "vision token ids in llm_config, inputs_embeds decoder with rank-3 position_ids "
        "and embedding sidecar), a chatml chat template, and the pure-ORT backend.",
        file=sys.stderr,
        flush=True,
    )


def resolve_cli_mode(args: argparse.Namespace) -> str:
    """Resolve effective execution mode (`'run'` or `'chat'`) from parsed CLI args."""
    raw_mode = str(getattr(args, "mode", "auto") or "auto").strip().lower()
    if raw_mode in ("run", "chat"):
        return raw_mode
    if getattr(args, "chat", False) or getattr(args, "turn", None):
        return "chat"
    if getattr(args, "prompt", None):
        return "run"
    return "chat"


_CHAT_LLM_EPILOG = r"""Examples:
  1. Interactive multi-turn chat on FPGA (Qwen3.5-0.8B, ORT backend):
     python3 software/llm/chat_llm.py \
       --backend ort \
       --bundle-dir build/llm_models/qwen35_0.8b_bundle \
       --plugin build/live_hw_driver/liblitenpu_ort.so \
       --uri npu:// \
       --max-new-tokens 256 --temperature 0.7

  2. Single-turn greedy prompt (Qwen3.5-0.8B):
     python3 software/llm/chat_llm.py \
       --backend ort \
       --bundle-dir build/llm_models/qwen35_0.8b_bundle \
       --plugin build/live_hw_driver/liblitenpu_ort.so \
       --uri npu:// \
       --temperature 0 --max-new-tokens 128 \
       --prompt "Explain what an FPGA is in two sentences."

  3. Multimodal image input (Qwen3.5-0.8B vision bundle):
     python3 software/llm/chat_llm.py \
       --backend ort \
       --bundle-dir build/llm_models/qwen35_0.8b_bundle \
       --plugin build/live_hw_driver/liblitenpu_ort.so \
       --uri npu:// \
       --image path/to/image.png \
       --prompt "Describe what is in this image."

  4. onnxruntime-genai backend (standard KV-only bundles like Qwen2.5):
     python3 software/llm/chat_llm.py \
       --backend genai \
       --bundle-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
       --plugin build/live_hw_driver/liblitenpu_ort.so \
       --uri npu:// \
       --prompt "What is 2+2? Answer briefly."
"""


def build_unified_arg_parser() -> argparse.ArgumentParser:
    """Build the unified LiteNPU LLM CLI parser covering ORT/GenAI & run/chat modes."""
    p = argparse.ArgumentParser(
        prog="chat_llm",
        description=(
            "Unified LiteNPU LLM runner & multi-turn chat CLI "
            "(supports pure ONNX Runtime and onnxruntime-genai backends)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_CHAT_LLM_EPILOG,
    )

    # Backend & mode selection
    p.add_argument(
        "--backend",
        choices=tuple(list_backends()),
        default="ort",
        help="Execution backend (default: ort).",
    )
    p.add_argument(
        "--mode",
        choices=("auto", "run", "chat"),
        default="auto",
        help=(
            "Execution mode: auto (default: --chat/--turn -> chat, --prompt -> run, "
            "else interactive chat), run (single-turn), or chat (multi-turn)."
        ),
    )
    p.add_argument(
        "--chat",
        action="store_true",
        default=False,
        help="Force multi-turn chat mode (equivalent to --mode chat).",
    )
    p.add_argument(
        "--inspect-only",
        action="store_true",
        default=False,
        help=(
            "Inspect bundle metadata, model adapter, backend compatibility, and hardware "
            "fingerprint without loading the model session."
        ),
    )

    # Bundle, plugin, execution provider & device URI
    p.add_argument(
        "--bundle-dir",
        type=Path,
        required=True,
        help="Exported/rewritten LiteNPU LLM bundle directory (model.onnx, pkgs/, llm_manifest.json).",
    )
    p.add_argument(
        "--plugin",
        type=Path,
        default=None,
        help=(
            "Path to liblitenpu_ort.so (auto-resolved from bundle/build dirs such as "
            "build/live_hw_driver/liblitenpu_ort.so when omitted)."
        ),
    )
    p.add_argument(
        "--ep",
        "--execution-provider",
        dest="execution_provider",
        choices=("custom_op", "plugin_ep"),
        default="custom_op",
        help="ORT execution provider mode: custom_op (default) or plugin_ep (LiteNPUExecutionProvider).",
    )
    p.add_argument(
        "--ep-plugin",
        type=Path,
        default=None,
        help="Path to liblitenpu_ort_ep.so (when --ep=plugin_ep; auto-resolved if omitted).",
    )
    p.add_argument(
        "--engine-mask",
        type=str,
        default=None,
        help="Optional engine bitmask forwarded to LiteNPUExecutionProvider (e.g. 0x1, 0x3).",
    )
    p.add_argument(
        "--fallback-policy",
        choices=("disabled", "auto_cpu", "force_cpu", "inherit"),
        default=None,
        help="Optional fallback policy forwarded to LiteNPUExecutionProvider.",
    )
    p.add_argument(
        "--uri",
        type=str,
        default="npu://",
        help="LiteNPU device URI (default: npu://).",
    )
    p.add_argument(
        "--hw-dir",
        type=Path,
        default=None,
        help="Optional HW build directory for hardware fingerprint telemetry / --verify-hw-parity.",
    )

    # Prompts, turns & template controls
    p.add_argument(
        "--prompt",
        type=str,
        action="append",
        default=None,
        help="Single-turn prompt string (repeatable; selects run mode under --mode auto).",
    )
    p.add_argument(
        "--raw-prompt",
        action="store_true",
        default=False,
        help="Do not apply chat template in single-turn run mode.",
    )
    p.add_argument(
        "--turn",
        type=str,
        action="append",
        default=None,
        help="Scripted multi-turn user message or /command (repeatable; runs chat non-interactively).",
    )
    p.add_argument(
        "--system",
        type=str,
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt for chat mode.",
    )
    p.add_argument(
        "--template",
        type=str,
        default=None,
        help=(
            "Explicit model adapter / chat template override (e.g. auto, qwen2.5, qwen3, "
            "qwen3.5, gemma, llama3, mistral, zephyr, deepseek, plain)."
        ),
    )

    # Generation & sampling parameters (mode-aware defaults where unset)
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum generated tokens per prompt/turn (default: 64 in run mode, 256 in chat mode).",
    )
    p.add_argument(
        "--max-context-len",
        type=int,
        default=2048,
        help="KV-cache context window cap in chat mode (default: 2048).",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (default: 0.0 greedy in run mode, 0.7 in chat mode).",
    )
    p.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Nucleus sampling top-p (default: 0.9).",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling cap (default: 50 in run mode, 40 in chat mode).",
    )
    p.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Repetition penalty >= 1.0 (default: 1.0 in run mode, 1.05 in chat mode).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42).",
    )
    p.add_argument(
        "--num-beams",
        type=int,
        default=1,
        help="Beam search width for onnxruntime-genai run mode (default: 1).",
    )
    p.add_argument(
        "--stop",
        type=str,
        action="append",
        default=[],
        help="Extra stop string for chat mode (repeatable).",
    )

    # Thinking & reasoning effort controls
    think_group = p.add_mutually_exclusive_group()
    think_group.add_argument(
        "--thinking",
        dest="thinking",
        action="store_true",
        default=None,
        help="Enable model thinking mode in the chat template (if supported; default off).",
    )
    think_group.add_argument(
        "--no-thinking",
        dest="thinking",
        action="store_false",
        default=None,
        help="Disable model thinking mode in the chat template (default).",
    )
    p.set_defaults(thinking=None)

    show_think_group = p.add_mutually_exclusive_group()
    show_think_group.add_argument(
        "--show-thinking",
        dest="show_thinking",
        action="store_true",
        help="Display `<think>` reasoning content during streaming (ANSI dimmed on TTY).",
    )
    show_think_group.add_argument(
        "--hide-thinking",
        dest="show_thinking",
        action="store_false",
        help="Hide `<think>` reasoning content during streaming (default).",
    )
    p.set_defaults(show_thinking=False)

    p.add_argument(
        "--effort",
        type=str.lower,
        default=None,
        choices=VALID_REASONING_EFFORTS,
        help=(
            "Reasoning effort (currently unsupported: native template reasoning_effort "
            "rendering is not implemented; prints a hint when non-off is requested)."
        ),
    )

    # Multimodal vision flags
    p.add_argument(
        "--image",
        type=str,
        action="append",
        default=None,
        help=(
            "Image file attached to the prompt / first user turn (repeatable; "
            "requires Qwen3.5 vision bundle + pure-ORT backend)."
        ),
    )
    p.add_argument(
        "--image-max-pixels",
        type=int,
        default=None,
        help="Maximum resized-image pixels (default: min(processor longest_edge, 262144)).",
    )

    # Streaming & output controls
    p.add_argument(
        "--no-stream",
        action="store_true",
        default=False,
        help="Disable token-by-token stdout streaming and print final response after completion.",
    )
    p.add_argument(
        "--quiet-metrics",
        action="store_true",
        default=False,
        help="Hide per-turn KV-cache and FPGA metric lines in chat mode.",
    )

    # ORT host execution & profiling controls
    p.add_argument(
        "--ort-threads",
        "--intra-op-threads",
        "--ort-intra-threads",
        "--intra-threads",
        dest="intra_op_threads",
        type=int,
        default=None,
        help="ORT intra-op CPU thread cap (default: unset -> min(4, cpu_count)).",
    )
    p.add_argument(
        "--inter-op-threads",
        "--ort-inter-threads",
        dest="inter_op_threads",
        type=int,
        default=None,
        help="ORT inter-op CPU thread cap (default: unset -> 1).",
    )
    p.add_argument(
        "--allow-spinning",
        "--ort-spin",
        dest="allow_spinning",
        type=_argparse_ort_spin_flag,
        default=None,
        metavar="{on,off,1,0}",
        help="Optional ORT intra/inter thread-pool allow_spinning toggle.",
    )
    p.add_argument(
        "--cpu-affinity",
        dest="cpu_affinity",
        type=str,
        default=None,
        help="Optional 0-based CPU core list/ranges (e.g. '0-3' or '0,2,4').",
    )

    merge_group = p.add_mutually_exclusive_group()
    merge_group.add_argument(
        "--merge-pending-token",
        dest="merge_pending_token",
        action="store_true",
        help="Fold prior turn's trailing pending token into next turn's prefill (default: on).",
    )
    merge_group.add_argument(
        "--no-merge-pending-token",
        dest="merge_pending_token",
        action="store_false",
        help="Disable pending-token merge between chat turns.",
    )
    p.set_defaults(merge_pending_token=True)

    iobind_group = p.add_mutually_exclusive_group()
    iobind_group.add_argument(
        "--use-host-iobinding",
        "--host-iobinding",
        dest="use_host_iobinding",
        action="store_true",
        help="Experimental opt-in (default: off): run ORT decoder steps via HOST CPU io_binding().",
    )
    iobind_group.add_argument(
        "--no-host-iobinding",
        dest="use_host_iobinding",
        action="store_false",
        help="Disable HOST CPU io_binding() (default).",
    )
    p.set_defaults(use_host_iobinding=False)

    p.add_argument(
        "--ort-profile",
        action="store_true",
        default=False,
        help="Enable opt-in ONNX Runtime per-operator profiling (default: off).",
    )
    p.add_argument(
        "--ort-profile-dir",
        type=Path,
        default=None,
        help="Optional directory for ORT profile trace JSON files when --ort-profile is enabled.",
    )

    # Hardware parity & telemetry JSON export
    p.add_argument(
        "--verify-hw-parity",
        action="store_true",
        default=False,
        help="Verify 0-ULP silicon parity against GoldenTileEmulator before generation.",
    )
    p.add_argument(
        "--parity-layers",
        type=int,
        default=2,
        help="Number of layers to check for --verify-hw-parity (default: 2).",
    )
    p.add_argument(
        "--json-out",
        "--metrics-json",
        dest="json_out",
        type=Path,
        default=None,
        help="Optional path to save run/chat JSON telemetry & metrics report.",
    )
    return p


def _write_json_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_chat_session_loop(
    session: BaseChatSession,
    *,
    turns: Sequence[str] | None = None,
    initial_images: Sequence[str] | None = None,
    stream: bool = True,
    quiet_metrics: bool = False,
    json_out: Path | None = None,
    backend_label: str | None = None,
) -> int:
    """Execute scripted or interactive multi-turn chat loop on an open/unopened `BaseChatSession`."""
    events: list[dict[str, Any]] = []
    exit_code = 0
    engine_label = str(backend_label or session.engine)

    with session:
        st0 = session.stats()
        vram_s = ""
        if "hw_session" in st0 and st0["hw_session"].get("vram_allocated_mib") is not None:
            vram_s = (
                f" | vram={st0['hw_session']['vram_allocated_mib']} MiB "
                f"(est_1x={st0['hw_session']['estimated_vram_1x_mib']} MiB)"
            )
        thinking_state = "on" if st0.get("thinking") else "off"
        thinking_cap = "supported" if st0.get("supports_thinking") else "unsupported"
        effort_val = st0.get("reasoning_effort") or "unset"
        if st0.get("supports_reasoning_effort"):
            effort_cap = "supported"
        elif st0.get("template_mentions_reasoning_effort"):
            effort_cap = "unsupported: template mentions reasoning_effort, native rendering unavailable"
        else:
            effort_cap = "unsupported"
        image_cap_label = "supported" if st0.get("supports_images") else "unsupported"
        manifest = getattr(session.backend, "manifest", {}) or {}
        model_label = manifest.get("repo_id", session.bundle_dir.name)
        print(
            f"[LiteNPU Chat] model={model_label} "
            f"| engine={engine_label} | adapter={st0.get('adapter', st0['template'])} "
            f"| template={st0['template']} | max_ctx={session.cfg.max_context_len} "
            f"| thinking={thinking_state} ({thinking_cap}) "
            f"| effort={effort_val} ({effort_cap}) "
            f"| images={image_cap_label} "
            f"| kv_dtype={st0['kv_dtype']} | load={st0['session_load_s']}s{vram_s}",
            flush=True,
        )

        img_list = list(initial_images or ())
        if img_list:
            image_cap = session.image_capability()
            if not image_cap["supported"]:
                print(
                    image_unsupported_hint(image_cap.get("reason")),
                    file=sys.stderr,
                    flush=True,
                )
                events.append(
                    {
                        "command": "--image",
                        "supported": False,
                        "reason": image_cap.get("reason"),
                        "requested": img_list,
                    }
                )
                exit_code = 2
            else:
                try:
                    queued = session.queue_images(img_list)
                except Exception as exc:
                    print(f"[chat] Failed to queue --image: {exc}", file=sys.stderr, flush=True)
                    events.append(
                        {
                            "command": "--image",
                            "supported": True,
                            "requested": img_list,
                            "error": str(exc),
                        }
                    )
                    exit_code = 2
                else:
                    for idx, img in enumerate(queued, start=1):
                        print(
                            f"[chat] Queued --image {idx}/{len(queued)} for first user turn: "
                            f"{img.path} grid={tuple(img.grid_thw)} "
                            f"visual_tokens={img.visual_tokens}",
                            flush=True,
                        )
                    events.append(
                        {
                            "command": "--image",
                            "supported": True,
                            "images": [img.to_dict() for img in queued],
                            "pending_image_count": len(session.pending_images),
                        }
                    )

        if exit_code == 0 and turns is not None:
            for item in turns:
                msg = item.strip()
                if not msg:
                    continue
                if msg.startswith("/"):
                    print(f"\nCommand > {msg}", flush=True)
                    if not handle_chat_command(
                        msg,
                        session,
                        stream=stream,
                        quiet_metrics=quiet_metrics,
                        events=events,
                    ):
                        break
                else:
                    print(f"\nYou > {msg}", flush=True)
                    print("Assistant > ", end="", flush=True)
                    res = session.send(msg, stream=stream)
                    if not stream:
                        print(res["response"], flush=True)
                    events.append(res)
                    if not quiet_metrics:
                        print_turn_metrics(res)
        elif exit_code == 0:
            try:
                import readline  # noqa: F401
            except ImportError:
                pass
            print(
                "Type your message and press Enter. Type /help for commands, /exit or Ctrl+D to quit.\n",
                flush=True,
            )
            while True:
                try:
                    line = input("You > ")
                except EOFError:
                    print("\nBye!", flush=True)
                    break
                except KeyboardInterrupt:
                    print("\n(Press /exit or Ctrl+D to quit)", flush=True)
                    continue
                text = line.strip()
                if not text:
                    continue
                if text.startswith("/"):
                    if not handle_chat_command(
                        text,
                        session,
                        stream=stream,
                        quiet_metrics=quiet_metrics,
                        events=events,
                    ):
                        print("Bye!", flush=True)
                        break
                    continue
                print("Assistant > ", end="", flush=True)
                res = session.send(text, stream=stream)
                if not stream:
                    print(res["response"], flush=True)
                events.append(res)
                if not quiet_metrics:
                    print_turn_metrics(res)

        final_stats = session.stats()
        manifest = getattr(session.backend, "manifest", {}) or {}
        vram_alloc = getattr(session.backend, "vram_allocated_mib", None)
        runner = getattr(session.backend, "runner", None)
        vram_total = getattr(runner, "vram_total_mib", None) if runner is not None else None

    if json_out is not None:
        turn_records = [ev for ev in events if isinstance(ev, dict) and "turn_index" in ev]
        report: dict[str, Any] = {
            "engine": engine_label,
            "backend": engine_label,
            "mode": "chat",
            "bundle_dir": sanitize_telemetry_path(session.bundle_dir),
            "uri": session.uri,
            "hw_fingerprint": final_stats.get("hw_fingerprint"),
            "final_stats": final_stats,
            "turns": turn_records,
            "events": events,
            "metrics_summary": build_metrics_summary(
                manifest,
                turn_records,
                vram_allocated_mib=vram_alloc,
                vram_total_mib=vram_total,
                ort_profile_enabled=False,
            ),
        }
        _write_json_report(Path(json_out), report)
    return exit_code


def run_chat_cli(
    session_or_factory: BaseChatSession | Callable[[argparse.Namespace, ChatConfig], BaseChatSession],
    parser: argparse.ArgumentParser | None = None,
    argv: list[str] | None = None,
    *,
    turns: Sequence[str] | None = None,
    initial_images: Sequence[str] | None = None,
    stream: bool = True,
    quiet_metrics: bool = False,
    json_out: Path | None = None,
    backend_label: str | None = None,
) -> int:
    """Run an interactive or scripted multi-turn chat CLI.

    Accepts either:
      1. A `BaseChatSession` instance directly (`run_chat_cli(session, turns=..., ...)`), or
      2. A legacy `(session_factory, parser, argv)` triplet matching `chat_common.run_chat_cli`.
    """
    if isinstance(session_or_factory, BaseChatSession):
        return _run_chat_session_loop(
            session_or_factory,
            turns=turns,
            initial_images=initial_images,
            stream=stream,
            quiet_metrics=quiet_metrics,
            json_out=json_out,
            backend_label=backend_label,
        )

    if parser is None:
        parser = build_unified_arg_parser()
    args = parser.parse_args(argv)
    engine_label = str(getattr(args, "_engine_label", getattr(args, "backend", "ort")))
    bundle_dir = getattr(args, "bundle_dir", None)
    try:
        adapter = detect_model_adapter(
            Path(bundle_dir) if bundle_dir is not None else None,
            template_override=getattr(args, "template", None),
        )
    except KeyError as exc:
        print(f"[chat] {exc}", file=sys.stderr, flush=True)
        return 2

    try:
        eff_thinking, eff_effort, cap_hints = adapter.resolve_capability_settings(
            thinking=getattr(args, "thinking", None),
            effort=getattr(args, "effort", None),
        )
    except ValueError as exc:
        print(f"[chat] invalid --effort: {exc}", file=sys.stderr, flush=True)
        return 2
    for hint in cap_hints:
        print(hint, flush=True)

    eff_max_new = (
        int(args.max_new_tokens) if getattr(args, "max_new_tokens", None) is not None else 256
    )
    eff_temp = (
        float(args.temperature) if getattr(args, "temperature", None) is not None else 0.7
    )
    eff_top_k = int(args.top_k) if getattr(args, "top_k", None) is not None else 40
    eff_rep = (
        float(args.repetition_penalty)
        if getattr(args, "repetition_penalty", None) is not None
        else 1.05
    )

    try:
        cfg = ChatConfig(
            system_prompt=getattr(args, "system", DEFAULT_SYSTEM_PROMPT),
            max_new_tokens=eff_max_new,
            max_context_len=int(getattr(args, "max_context_len", 2048)),
            temperature=eff_temp,
            top_p=float(getattr(args, "top_p", 0.9)),
            top_k=eff_top_k,
            repetition_penalty=eff_rep,
            stop_strings=tuple(getattr(args, "stop", ()) or ()),
            seed=int(getattr(args, "seed", 42)),
            thinking=eff_thinking,
            show_thinking=bool(getattr(args, "show_thinking", False)),
            effort=eff_effort,
            template=getattr(args, "template", None),
            image_max_pixels=getattr(args, "image_max_pixels", None),
            merge_pending_token=bool(getattr(args, "merge_pending_token", True)),
        )
    except ValueError as exc:
        print(f"[chat] {exc}", file=sys.stderr, flush=True)
        return 2

    session_obj = session_or_factory(args, cfg)
    if getattr(args, "hw_dir", None) is not None and getattr(session_obj, "hw_dir", None) is None:
        session_obj.hw_dir = Path(args.hw_dir)
    return _run_chat_session_loop(
        session_obj,
        turns=getattr(args, "turn", None),
        initial_images=getattr(args, "image", None),
        stream=not bool(getattr(args, "no_stream", False)),
        quiet_metrics=bool(getattr(args, "quiet_metrics", False)),
        json_out=getattr(args, "json_out", None),
        backend_label=engine_label,
    )


# --------------------------------------------------------------------------- #
# Unified CLI Frontend Class                                                  #
# --------------------------------------------------------------------------- #


class CliLlmFrontend(BaseLlmFrontend):
    """Unified single-turn & multi-turn CLI frontend backed by `backend.registry`."""

    name: str = "cli"
    description: str = (
        "Unified LiteNPU LLM CLI supporting pure ONNX Runtime and onnxruntime-genai "
        "in single-turn run or multi-turn chat mode."
    )

    @classmethod
    def build_arg_parser(cls) -> argparse.ArgumentParser:
        return build_unified_arg_parser()

    def _run_inspect_only(self, args: argparse.Namespace, adapter: Any) -> int:
        spec = get_backend_spec(args.backend)
        manifest: dict[str, Any] = {}
        manifest_p = Path(args.bundle_dir) / "llm_manifest.json"
        if manifest_p.is_file():
            try:
                raw_m = json.loads(manifest_p.read_text(encoding="utf-8"))
                if isinstance(raw_m, dict):
                    manifest = raw_m
            except Exception:
                manifest = {}

        lib_so = resolve_liblitenpu_path(
            args.plugin,
            ep_plugin_so=args.ep_plugin,
            search_dirs=(args.bundle_dir, _get_build_dir_stdlib("live_hw_driver")),
        )
        hw_fp = collect_hw_fingerprint(
            lib_so=lib_so,
            uri=args.uri,
            hw_dir=args.hw_dir,
            bundle_dir=args.bundle_dir,
            manifest=manifest or None,
        )
        report: dict[str, Any] = {
            "backend": spec.name,
            "mode": "inspect",
            "bundle_dir": sanitize_telemetry_path(args.bundle_dir),
            "uri": args.uri,
            "repo_id": manifest.get("repo_id"),
            "architecture": manifest.get("architecture"),
            "model_adapter": adapter.describe(),
            "backend_capabilities": {
                "supports_vision": bool(spec.supports_vision),
                "supports_kv_slot_export": bool(spec.supports_kv_slot_export),
            },
            "hw_fingerprint": hw_fp,
        }
        rc = 0
        if spec.name == "genai":
            from litenpu.software.llm.backend.genai import inspect_genai_bundle

            compat = inspect_genai_bundle(args.bundle_dir)
            report["genai_compatibility"] = compat.to_dict()
            if not compat.supported:
                rc = 2
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        if args.json_out is not None:
            _write_json_report(Path(args.json_out), report)
        return rc

    def _run_single_turn(
        self,
        args: argparse.Namespace,
        *,
        adapter: Any,
        plugin_so: Path | None,
        eff_thinking: bool,
        eff_effort: str | None,
    ) -> int:
        backend_name = str(args.backend)
        prompts = list(args.prompt or [DEFAULT_SINGLE_TURN_PROMPT])
        max_new_tokens = (
            int(args.max_new_tokens) if args.max_new_tokens is not None else 64
        )
        temperature = float(args.temperature) if args.temperature is not None else 0.0
        top_k = int(args.top_k) if args.top_k is not None else 50
        repetition_penalty = (
            float(args.repetition_penalty) if args.repetition_penalty is not None else 1.0
        )
        stream = not bool(args.no_stream)
        engine_label = (
            "onnxruntime"
            if backend_name == "ort"
            else ("onnxruntime-genai" if backend_name == "genai" else backend_name)
        )

        report: dict[str, Any] = {
            "engine": engine_label,
            "backend": backend_name,
            "mode": "run",
            "bundle_dir": sanitize_telemetry_path(args.bundle_dir),
            "uri": args.uri,
            "runs": [],
        }
        if backend_name == "ort" and args.execution_provider == "plugin_ep":
            report["execution_provider"] = "plugin_ep"
        if args.image:
            report["image_paths"] = [sanitize_telemetry_path(p) for p in args.image]

        if args.verify_hw_parity:
            from litenpu.software.llm.common.quant_compile import verify_bundle_hw_parity

            parity_plugin = plugin_so
            if parity_plugin is None:
                parity_plugin = resolve_ep_plugin_path(
                    args.ep_plugin,
                    plugin_path=plugin_so,
                    search_dirs=(args.bundle_dir, _get_build_dir_stdlib("live_hw_driver")),
                )
            print(f"[parity] Checking 0-ULP hardware parity on {args.uri}...", flush=True)
            parity = verify_bundle_hw_parity(
                args.bundle_dir,
                parity_plugin,
                args.hw_dir,
                args.uri,
                max_layers_check=args.parity_layers,
            )
            report["hw_parity"] = parity
            print(f"[parity] {parity}", flush=True)

        eff_profile_dir = args.ort_profile_dir
        if args.ort_profile and eff_profile_dir is None and args.json_out is not None:
            eff_profile_dir = args.json_out.parent

        if backend_name == "ort":
            runner = create_runner(
                "ort",
                args.bundle_dir,
                plugin_so,
                args.uri,
                intra_op_num_threads=args.intra_op_threads,
                hw_dir=args.hw_dir,
                enable_ort_profile=bool(args.ort_profile),
                ort_profile_dir=eff_profile_dir,
                use_host_iobinding=bool(args.use_host_iobinding),
                execution_provider=args.execution_provider,
                ep_plugin_so=args.ep_plugin,
                engine_mask=args.engine_mask,
                fallback_policy=args.fallback_policy,
            )
        elif backend_name == "genai":
            assert plugin_so is not None
            runner = create_runner(
                "genai",
                args.bundle_dir,
                plugin_so,
                args.uri,
                hw_dir=args.hw_dir,
            )
        else:
            runner = create_runner(
                backend_name,
                args.bundle_dir,
                plugin_so,
                args.uri,
                hw_dir=args.hw_dir,
            )

        assistant_prefix = adapter.format_assistant_prefix(
            enable_thinking=eff_thinking,
            effort=None,
        )
        prefix_open = prefix_opens_thinking(assistant_prefix)

        with runner:
            if args.image:
                if not adapter.supports_image_placeholders:
                    _print_image_unsupported(
                        backend_name,
                        "image input requires a chatml chat template; "
                        f"bundle template family is '{adapter.family}'",
                    )
                    return 2
                image_support_fn = getattr(runner, "image_support", None)
                if not callable(image_support_fn):
                    _print_image_unsupported(
                        backend_name,
                        f"backend '{backend_name}' does not support image input",
                    )
                    return 2
                image_cap = image_support_fn(max_pixels=args.image_max_pixels)
                if not image_cap.get("supported"):
                    _print_image_unsupported(
                        backend_name,
                        str(image_cap.get("reason") or "unsupported image bundle"),
                    )
                    return 2

            for idx, pr in enumerate(prompts):
                if args.image:
                    print(
                        f"\n=== [{backend_name}] Prompt {idx + 1} (+{len(args.image)} image(s)): {pr} ===",
                        flush=True,
                    )
                else:
                    print(f"\n=== [{backend_name}] Prompt {idx + 1}: {pr} ===", flush=True)

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature,
                    "top_p": float(args.top_p),
                    "top_k": top_k,
                    "repetition_penalty": repetition_penalty,
                    "raw_prompt": bool(args.raw_prompt),
                    "stream": stream,
                    "seed": int(args.seed),
                    "thinking": eff_thinking,
                    "effort": eff_effort,
                }
                if backend_name == "ort" and args.image:
                    gen_kwargs["image_paths"] = [Path(p) for p in args.image]
                    gen_kwargs["max_pixels"] = args.image_max_pixels
                elif backend_name == "genai":
                    gen_kwargs["num_beams"] = int(args.num_beams)

                try:
                    if stream and adapter.supports_thinking:
                        real_stdout = sys.stdout
                        flt = ThinkingStreamFilter(
                            real_stdout,
                            prefix_open=prefix_open,
                            show_thinking=bool(args.show_thinking),
                        )
                        sys.stdout = flt
                        try:
                            res = runner.generate(pr, **gen_kwargs)
                        finally:
                            sys.stdout = real_stdout
                            flt.close()
                    else:
                        res = runner.generate(pr, **gen_kwargs)
                except (FileNotFoundError, ValueError, RuntimeError) as exc:
                    if args.image:
                        print(
                            f"[{backend_name}] Image input error: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                        return 2
                    raise

                if not stream:
                    print(res.get("response", ""), flush=True)

                # Normalize parity fields (`generated_text` and `ttft_s`).
                res.setdefault("generated_text", res.get("response", ""))
                if "ttft_s" not in res and res.get("ttft_ms") is not None:
                    res["ttft_s"] = round(float(res["ttft_ms"]) / 1000.0, 6)
                report["runs"].append(res)

                print(
                    f"[metrics] engine={engine_label} prompt_toks={res['prompt_tokens']} "
                    f"gen_toks={res['generated_tokens']} TTFT={res['ttft_ms']}ms ({res['prefill_tok_s']} tok/s) "
                    f"decode={res['decode_ms_per_tok']}ms/tok ({res['decode_tok_s']} tok/s) "
                    f"load={res['session_load_s']}s",
                    flush=True,
                )
                if "image_tokens" in res:
                    print(
                        f"[image] count={res['image_count']} visual_tokens={res['image_tokens']} "
                        f"text_prompt_toks={res['text_prompt_tokens']} grids={res['image_grids']} "
                        f"rope_delta={res['rope_delta']} max_pixels={res['max_pixels_used']} "
                        f"preprocess={res['vision_preprocess_s']}s vision_encode={res['vision_encode_s']}s",
                        flush=True,
                    )
                if "hw_telemetry" in res:
                    t = res["hw_telemetry"]
                    print(
                        f"[hw] device={t['device']} vram_alloc={t['vram_allocated_mib']} MiB "
                        f"(est_1x={res['estimated_vram_1x_mib']} MiB) jobs={t['jobs_completed']} "
                        f"per_core={t['per_core_jobs']} cycles={t['hw_cycles']} failed={t['failed_jobs']}",
                        flush=True,
                    )

            report["hw_fingerprint"] = getattr(runner, "hw_fingerprint", None)
            report["metrics_summary"] = build_metrics_summary(
                getattr(runner, "manifest", {}) or {},
                report["runs"],
                vram_allocated_mib=getattr(runner, "vram_allocated_mib", None),
                vram_total_mib=getattr(runner, "vram_total_mib", None),
                ort_profile_enabled=bool(args.ort_profile and backend_name == "ort"),
            )
            if report["runs"]:
                primary = report["runs"][0]
                for key in (
                    "prompt",
                    "response",
                    "generated_text",
                    "generated_ids",
                    "prompt_tokens",
                    "generated_tokens",
                    "ttft_s",
                    "ttft_ms",
                    "prefill_tok_s",
                    "decode_tok_s",
                    "hw_telemetry",
                ):
                    if key in primary:
                        report[key] = primary[key]
            if backend_name == "ort" and args.use_host_iobinding:
                report["host_iobinding"] = True
            if backend_name == "ort" and args.ort_profile:
                end_prof = getattr(runner, "end_ort_profiling", None)
                ort_prof = end_prof() if callable(end_prof) else None
                if ort_prof is not None:
                    report["ort_profile"] = ort_prof
                    if ort_prof.get("status") == "ok":
                        print(
                            f"[ort-profile] status=ok file={ort_prof.get('profile_file')} "
                            f"node_events={ort_prof.get('total_node_events')} "
                            f"custom_op_us={ort_prof.get('litenpu_custom_op_us')} "
                            f"host_op_us={ort_prof.get('host_op_us')}",
                            flush=True,
                        )
                    else:
                        print(
                            f"[ort-profile] status=error error={ort_prof.get('error')}",
                            flush=True,
                        )

        if args.json_out is not None:
            _write_json_report(Path(args.json_out), report)
        return 0

    def _run_chat_mode(
        self,
        args: argparse.Namespace,
        *,
        plugin_so: Path | None,
        eff_thinking: bool,
        eff_effort: str | None,
    ) -> int:
        backend_name = str(args.backend)
        max_new_tokens = (
            int(args.max_new_tokens) if args.max_new_tokens is not None else 256
        )
        temperature = float(args.temperature) if args.temperature is not None else 0.7
        top_k = int(args.top_k) if args.top_k is not None else 40
        repetition_penalty = (
            float(args.repetition_penalty) if args.repetition_penalty is not None else 1.05
        )

        try:
            cfg = ChatConfig(
                system_prompt=args.system,
                max_new_tokens=max_new_tokens,
                max_context_len=int(args.max_context_len),
                temperature=temperature,
                top_p=float(args.top_p),
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                stop_strings=tuple(args.stop or ()),
                seed=int(args.seed),
                thinking=eff_thinking,
                show_thinking=bool(args.show_thinking),
                effort=eff_effort,
                template=args.template,
                image_max_pixels=args.image_max_pixels,
                merge_pending_token=bool(args.merge_pending_token),
            )
        except ValueError as exc:
            print(f"[chat] {exc}", file=sys.stderr, flush=True)
            return 2

        extra_kwargs: dict[str, Any] = {}
        if backend_name == "ort":
            ort_opts = OrtExecutionOptions(
                intra_op_num_threads=args.intra_op_threads,
                inter_op_num_threads=args.inter_op_threads,
                allow_spinning=args.allow_spinning,
                cpu_affinity=parse_cpu_affinity_spec(args.cpu_affinity),
            )
            eff_profile_dir = args.ort_profile_dir
            if args.ort_profile and eff_profile_dir is None and args.json_out is not None:
                eff_profile_dir = args.json_out.parent
            extra_kwargs.update(
                {
                    "ort_exec_options": ort_opts,
                    "merge_pending_token": bool(args.merge_pending_token),
                    "enable_ort_profile": bool(args.ort_profile),
                    "ort_profile_dir": eff_profile_dir,
                    "use_host_iobinding": bool(args.use_host_iobinding),
                    "execution_provider": args.execution_provider,
                    "ep_plugin_so": args.ep_plugin,
                    "engine_mask": args.engine_mask,
                    "fallback_policy": args.fallback_policy,
                }
            )

        session = create_chat_session(
            backend_name,
            bundle_dir=args.bundle_dir,
            plugin_so=plugin_so,
            uri=args.uri,
            config=cfg,
            hw_dir=args.hw_dir,
            **extra_kwargs,
        )
        return _run_chat_session_loop(
            session,
            turns=args.turn,
            initial_images=args.image,
            stream=not bool(args.no_stream),
            quiet_metrics=bool(args.quiet_metrics),
            json_out=args.json_out,
            backend_label=backend_name,
        )

    def run(self, args: argparse.Namespace) -> int:
        backend_name = str(args.backend).strip().lower()
        mode = resolve_cli_mode(args)

        # Validate scalar arguments cleanly (exit code 2, no traceback).
        if args.image_max_pixels is not None and int(args.image_max_pixels) <= 0:
            print("[cli] --image-max-pixels must be a positive integer.", file=sys.stderr, flush=True)
            return 2
        if args.intra_op_threads is not None and int(args.intra_op_threads) <= 0:
            print("[cli] --intra-op-threads must be a positive integer.", file=sys.stderr, flush=True)
            return 2
        if args.inter_op_threads is not None and int(args.inter_op_threads) <= 0:
            print("[cli] --inter-op-threads must be a positive integer.", file=sys.stderr, flush=True)
            return 2
        if args.cpu_affinity is not None:
            try:
                parse_cpu_affinity_spec(args.cpu_affinity)
            except ValueError as exc:
                print(f"[cli] invalid --cpu-affinity: {exc}", file=sys.stderr, flush=True)
                return 2
        if args.image and args.raw_prompt:
            print(
                "[cli] --image cannot be combined with --raw-prompt.",
                file=sys.stderr,
                flush=True,
            )
            return 2

        try:
            spec = get_backend_spec(backend_name)
        except KeyError as exc:
            print(f"[cli] {exc}", file=sys.stderr, flush=True)
            return 2

        if args.image and not spec.supports_vision:
            _print_image_unsupported(
                backend_name,
                f"backend '{backend_name}' does not support image input",
            )
            return 2
        if args.image:
            for raw_img in args.image:
                s = str(raw_img).strip()
                if not s.startswith("data:") and not Path(s).is_file():
                    print(
                        f"[{backend_name}] Image file not found: {raw_img}",
                        file=sys.stderr,
                        flush=True,
                    )
                    return 2

        try:
            adapter = detect_model_adapter(
                args.bundle_dir,
                template_override=args.template,
            )
        except KeyError as exc:
            print(f"[cli] invalid --template: {exc}", file=sys.stderr, flush=True)
            return 2

        if args.inspect_only:
            return self._run_inspect_only(args, adapter)

        if backend_name == "genai" and args.execution_provider == "plugin_ep":
            print(
                "[genai] --ep plugin_ep is only supported with --backend ort.",
                file=sys.stderr,
                flush=True,
            )
            return 2

        try:
            eff_thinking, eff_effort, cap_hints = adapter.resolve_capability_settings(
                thinking=args.thinking,
                effort=args.effort,
            )
        except ValueError as exc:
            print(f"[cli] invalid --effort: {exc}", file=sys.stderr, flush=True)
            return 2
        for hint in cap_hints:
            print(hint, flush=True)

        # Fail fast on GenAI bundle compatibility BEFORE touching plugin/og.Model.
        genai_bundle_err_cls: type[BaseException] | None = None
        if backend_name == "genai":
            from litenpu.software.llm.backend.genai import (
                GenaiBundleError,
                require_genai_bundle_supported,
            )

            genai_bundle_err_cls = GenaiBundleError
            try:
                require_genai_bundle_supported(args.bundle_dir)
            except GenaiBundleError as exc:
                print(f"[genai] {exc}", file=sys.stderr, flush=True)
                return 2

        need_custom_op_plugin = backend_name == "genai" or (
            backend_name == "ort" and args.execution_provider == "custom_op"
        )
        try:
            plugin_so = _resolve_plugin_path_or_none(
                args.plugin,
                bundle_dir=args.bundle_dir,
                required=need_custom_op_plugin,
            )
        except FileNotFoundError as exc:
            print(f"[{backend_name}] {exc}", file=sys.stderr, flush=True)
            return 2

        try:
            if mode == "run":
                return self._run_single_turn(
                    args,
                    adapter=adapter,
                    plugin_so=plugin_so,
                    eff_thinking=eff_thinking,
                    eff_effort=eff_effort,
                )
            return self._run_chat_mode(
                args,
                plugin_so=plugin_so,
                eff_thinking=eff_thinking,
                eff_effort=eff_effort,
            )
        except BaseException as exc:
            if genai_bundle_err_cls is not None and isinstance(exc, genai_bundle_err_cls):
                print(f"[genai] {exc}", file=sys.stderr, flush=True)
                return 2
            raise


def main(argv: list[str] | None = None) -> int:
    """Entry point for the unified LiteNPU LLM CLI."""
    parser = build_unified_arg_parser()
    args = parser.parse_args(argv)
    return CliLlmFrontend().run(args)


__all__ = [
    "CliLlmFrontend",
    "DEFAULT_SINGLE_TURN_PROMPT",
    "build_unified_arg_parser",
    "main",
    "resolve_cli_mode",
    "run_chat_cli",
]
