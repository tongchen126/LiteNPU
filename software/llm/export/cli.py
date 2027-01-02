#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unified CLI for exporting SafeTensors or pre-exported ONNX LLMs to LiteNPU W4A8 bundles.

Never imports `onnxruntime`, `onnxruntime_genai`, `fastapi`, `hf_exporter`, or
`onnx_exporter` at module import time; exporter modules are loaded lazily only
when `main()` dispatches the chosen source mode.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from litenpu.adapters.onnxruntime import ep_context as _ep_context
from litenpu.common import (
    LOWBIT_GROUP_SIZES,
    get_build_dir,
    load_hw_config_from_dir,
)
from litenpu.compiler.plan_payload import (
    INTERNAL_TILE_BLOCKED_MODES,
    ONCHIP_IO_STAGING_MODES,
)
from litenpu.software.llm.common.quant_compile import (
    SUPPORTED_W4_CALIB_MODES,
    SUPPORTED_W4_SCHEMES,
    validate_w4_hw_support,
)
from litenpu.software.llm.export.base import LlmExportOptions
from litenpu.software.llm.export.registry import create_exporter


_CLI_EPILOG = """Examples (Qwen3.5-0.8B):
  # 1) Export from pre-exported ONNX repo (recommended for Qwen3.5-0.8B multimodal/GDN):
  python3 software/llm/export_llm.py \\
    --from-onnx onnx-community/Qwen3.5-0.8B-ONNX \\
    --onnx-subpath onnx/model_q4f16.onnx \\
    --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \\
    --out-dir build/llm_models/qwen35_0.8b_bundle \\
    --block-size 128 --prefill-m-tiers 8,16,32 \\
    --parallel-profile llm_decoder --workers 4

  # 2) Export from a local pre-exported ONNX file:
  python3 software/llm/export_llm.py \\
    --from-onnx build/llm_models/onnx-community__Qwen3.5-0.8B-ONNX/src/onnx/model_q4f16.onnx \\
    --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \\
    --out-dir build/llm_models/qwen35_0.8b_bundle \\
    --block-size 128 --prefill-m 32 --workers 4

  # 3) Export directly from HuggingFace / ModelScope SafeTensors (repo ID or local dir):
  python3 software/llm/export_llm.py \\
    --from-hf Qwen/Qwen3.5-0.8B \\
    --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \\
    --out-dir build/llm_models/qwen35_0.8b_hf_bundle \\
    --prefill-m 32 --workers 4

Notes:
  * --hw-dir must enable HWFeature.LOWBIT (e.g. --features FULL or VIT+LOWBIT, not bare VIT).
  * --from-hf supports text-decoder export; use --from-onnx if vision_encoder.onnx image input is needed.
"""

_DEFAULT_ONNX_SUBPATH_CANDIDATES: tuple[str, ...] = (
    "onnx/model_q4.onnx",
    "onnx/model_q4f16.onnx",
    "onnx/model_fp16.onnx",
    "onnx/model.onnx",
    "model.onnx",
)


def build_export_arg_parser() -> argparse.ArgumentParser:
    """Build the unified `export_llm` CLI argument parser."""
    p = argparse.ArgumentParser(
        prog="export_llm",
        description=(
            "Unified LiteNPU W4A8 LLM exporter: compile HuggingFace/ModelScope "
            "SafeTensors or rewrite pre-exported ONNX LLMs into hardware-ready bundles."
        ),
        epilog=_CLI_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--from-hf",
        metavar="REPO_OR_DIR",
        type=str,
        default=None,
        help=(
            "Export from a HuggingFace/ModelScope SafeTensors repo ID "
            "(e.g. Qwen/Qwen3.5-0.8B) or a local SafeTensors directory "
            "(containing config.json + model.safetensors)."
        ),
    )
    src.add_argument(
        "--from-onnx",
        metavar="PATH_OR_REPO",
        type=str,
        default=None,
        help=(
            "Export/rewrite from a local pre-exported .onnx file (or directory) "
            "or a HuggingFace/ModelScope ONNX repo ID "
            "(e.g. onnx-community/Qwen3.5-0.8B-ONNX)."
        ),
    )
    p.add_argument(
        "--onnx-subpath",
        type=str,
        default=None,
        help=(
            "Optional ONNX file subpath inside a --from-onnx Hub repo or local "
            "directory (e.g. onnx/model_q4f16.onnx). Only valid with --from-onnx."
        ),
    )
    p.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="Optional directory containing tokenizer.json / config.json when using --from-onnx.",
    )
    p.add_argument(
        "--hf-endpoint",
        type=str,
        default=None,
        help="Model hub URL (default: $HF_ENDPOINT or https://modelscope.cn/models).",
    )
    p.add_argument(
        "--hw-dir",
        type=Path,
        required=True,
        help="Hardware build directory containing csr.csv / hw_manifest.json.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output bundle directory (defaults under build/llm_models/).",
    )
    p.add_argument(
        "--prefill-m",
        type=int,
        default=32,
        help="Prefill strip token count M (default: 32; 1 disables prefill sibling).",
    )
    p.add_argument(
        "--prefill-m-tiers",
        type=str,
        default=None,
        help=(
            "Opt-in comma-separated sorted prefill M tiers (recommended for production multi-length "
            "LLM serving: --prefill-m-tiers 8,16,32 or 1,8,16,32; default cap <=4 total tiers "
            "including M=1; unset preserves legacy single --prefill-m export)."
        ),
    )
    p.add_argument(
        "--allow-more-tiers",
        action="store_true",
        default=False,
        help="Allow >4 total M-tiers with --prefill-m-tiers (up to hard limit 8).",
    )
    p.add_argument(
        "--enable-wrapper-fusion",
        dest="enable_wrapper_fusion",
        action="store_true",
        help="Enable adapter-local per-island wrapper fusion attribute emission (default: enabled).",
    )
    p.add_argument(
        "--no-wrapper-fusion",
        "--disable-wrapper-fusion",
        dest="enable_wrapper_fusion",
        action="store_false",
        help="Disable adapter-local per-island wrapper fusion attribute emission.",
    )
    p.add_argument(
        "--onchip-io-staging",
        choices=ONCHIP_IO_STAGING_MODES,
        default="force_m1",
        help=(
            "ONCHIP scratchpad graph-IO staging policy for compiled islands: "
            "force_m1 (default, stage M=1 and M>1 inputs when ONCHIP arena fits), "
            "auto (stage M>1 inputs only), or off (disable ONCHIP IO staging)."
        ),
    )
    p.add_argument(
        "--internal-tile-blocked",
        choices=INTERNAL_TILE_BLOCKED_MODES,
        default="auto",
        help="Internal tile-blocked activation layout policy: auto (default) or off.",
    )
    p.add_argument(
        "--block-size",
        type=int,
        choices=LOWBIT_GROUP_SIZES,
        default=32,
        help=(
            "Target W4A8 group size in {16, 32, 64, 128} (must be a multiple of hardware tile_k; "
            "default: 32; passing 64 or 128 re-quantizes MatMulNBits and dense weights to that block_size)."
        ),
    )
    p.add_argument(
        "--w4-calib",
        choices=SUPPORTED_W4_CALIB_MODES,
        default="auto",
        help=(
            "Vectorized W4 weight calibration mode: auto (minmax for <=32, awq_mse/mse for >=64), "
            "minmax, mse, or awq_mse (default: auto)."
        ),
    )
    p.add_argument(
        "--w4-scheme",
        choices=SUPPORTED_W4_SCHEMES,
        default="asym",
        help="W4 per-group quantization scheme: asym (UINT4 per-group zp) or sym (zp=8) (default: asym).",
    )
    p.add_argument(
        "--reblock-nbits",
        action="store_true",
        default=False,
        help=(
            "When rewriting pre-quantized ONNX MatMulNBits models, force re-quantization to "
            "--block-size even when --block-size is 32."
        ),
    )
    p.add_argument(
        "--smooth-alpha",
        type=float,
        default=0.5,
        help="SmoothQuant migration alpha in [0, 1] for --from-hf (default: 0.5).",
    )
    p.add_argument(
        "--lm-head-dtype",
        choices=("fp16", "keep", "w4", "auto"),
        default=None,
        help=(
            "LM head mode: fp16/w4/auto for --from-hf (default: fp16; w4 compiles a pure-HW W4A8 NPU "
            "`lm_head` island with calibrated per-token unit output scaling), keep/w4/auto for --from-onnx "
            "(default: keep; w4 offloads dense or existing MatMulNBits LM head to NPU; auto selects "
            "NPU w4 vs host CPU quantitatively from DMA width, port count, clock, cores, and VRAM headroom)."
        ),
    )
    p.add_argument(
        "--slice-lm-head-last-token",
        "--lm-head-last-token",
        dest="slice_lm_head_last_token",
        action="store_true",
        help=(
            "When retaining a host lm_head (--lm-head-dtype fp16 for --from-hf or keep for "
            "--from-onnx), insert a last-token Slice ([B, S, H] -> [B, 1, H]) before final_norm / "
            "lm_head (default: enabled)."
        ),
    )
    p.add_argument(
        "--no-slice-lm-head-last-token",
        dest="slice_lm_head_last_token",
        action="store_false",
        help="Disable automatic last-token Slice insertion before retained host lm_head.",
    )
    p.set_defaults(enable_wrapper_fusion=True, slice_lm_head_last_token=True)
    p.add_argument(
        "--max-layers",
        type=int,
        default=None,
        help="Optional layer cap for fast smoke tests (--from-hf).",
    )
    p.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
        help="Max precomputed RoPE sequence length (--from-hf; default: 2048).",
    )
    p.add_argument(
        "--max-offload-out-features",
        type=int,
        default=65536,
        help="Exclude projections with N >= limit as LM head guard (--from-onnx; default: 65536).",
    )
    p.add_argument(
        "--calib-prompts",
        type=int,
        default=6,
        help="Number of ORT tap calibration prompts (--from-onnx; default: 6).",
    )
    p.add_argument(
        "--max-calib-tokens",
        type=int,
        default=64,
        help="Max tokens per calibration prompt (--from-onnx; default: 64).",
    )
    p.add_argument(
        "--parallel-profile",
        choices=("auto", "serial", "llm_decoder"),
        default=None,
        help="Multi-core parallel policy profile from spec/parallel_policy.json (default: policy default_profile).",
    )
    p.add_argument(
        "--num-cores",
        type=int,
        default=None,
        help="Override target core count for sharding (default: auto-detected from --hw-dir csr.csv).",
    )
    p.add_argument(
        "--output-format",
        choices=_ep_context.OUTPUT_FORMATS,
        default=_ep_context.DEFAULT_OUTPUT_FORMAT,
        help="Subgraph output format: custom_op (default) or epcontext (standard com.microsoft::EPContext).",
    )
    p.add_argument(
        "--ep-embed-mode",
        type=int,
        choices=(0, 1),
        default=0,
        help=(
            "EPContext payload mode when --output-format=epcontext: "
            "0=relative sidecar (default for LLM bundles), 1=embedded raw bytes."
        ),
    )
    p.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel island compile workers (default: 4).",
    )
    return p


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_export_arg_parser().parse_args(list(argv) if argv is not None else None)


def _resolve_local_onnx_in_dir(local_dir: Path, onnx_subpath: str | None = None) -> Path:
    """Resolve the decoder `.onnx` file inside a local directory."""
    if onnx_subpath:
        cand = local_dir / onnx_subpath.lstrip("/")
        if cand.is_file():
            return cand
        raise FileNotFoundError(
            f"ONNX subpath '{onnx_subpath}' not found inside directory '{local_dir}'."
        )
    for rel in _DEFAULT_ONNX_SUBPATH_CANDIDATES:
        cand = local_dir / rel
        if cand.is_file():
            return cand
    found: list[Path] = []
    for sub in (local_dir, local_dir / "onnx"):
        if sub.is_dir():
            found.extend(sorted(p for p in sub.glob("*.onnx") if p.is_file()))
    non_sidecar = [
        p
        for p in found
        if not p.name.lower().startswith(("embed_tokens", "vision_encoder", "vision_model"))
    ]
    if non_sidecar:
        return non_sidecar[0]
    if found:
        return found[0]
    raise FileNotFoundError(
        f"No `.onnx` file found inside directory '{local_dir}'; pass --onnx-subpath explicitly."
    )


def _build_export_options(
    args: argparse.Namespace,
    *,
    lm_head_dtype: str,
    repo_id: str | None,
    tokenizer_dir: Path | None,
) -> LlmExportOptions:
    return LlmExportOptions(
        prefill_m=args.prefill_m,
        prefill_m_tiers=args.prefill_m_tiers,
        allow_more_tiers=args.allow_more_tiers,
        enable_wrapper_fusion=args.enable_wrapper_fusion,
        onchip_io_staging=args.onchip_io_staging,
        internal_tile_blocked=args.internal_tile_blocked,
        block_size=args.block_size,
        w4_calib=args.w4_calib,
        w4_scheme=args.w4_scheme,
        reblock_nbits=args.reblock_nbits,
        smooth_alpha=args.smooth_alpha,
        lm_head_dtype=lm_head_dtype,
        slice_lm_head_last_token=args.slice_lm_head_last_token,
        max_layers=args.max_layers,
        max_seq_len=args.max_seq_len,
        max_offload_out_features=args.max_offload_out_features,
        calib_prompts=args.calib_prompts,
        max_calib_tokens=args.max_calib_tokens,
        parallel_profile=args.parallel_profile,
        num_cores=args.num_cores,
        hw_dir=args.hw_dir,
        output_format=args.output_format,
        ep_embed_mode=args.ep_embed_mode,
        workers=args.workers,
        repo_id=repo_id,
        tokenizer_dir=tokenizer_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_export_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.from_hf is not None and args.onnx_subpath is not None:
        parser.error("--onnx-subpath can only be used with --from-onnx")

    hw_cfg = load_hw_config_from_dir(args.hw_dir)
    validate_w4_hw_support(hw_cfg, hw_dir=args.hw_dir)

    if args.from_onnx is not None:
        exporter = create_exporter("onnx")
        lm_mode = exporter.resolve_lm_head_dtype(args.lm_head_dtype)
        src_raw = str(args.from_onnx)
        src_path = Path(src_raw)
        if src_path.is_file() or src_raw.lower().endswith(".onnx"):
            onnx_path = src_path
            out_dir = args.out_dir or (
                Path(get_build_dir()) / "llm_models" / f"{onnx_path.stem}_litenpu" / "bundle"
            )
            tok_dir = args.tokenizer_dir
            repo_id = None
        elif src_path.is_dir():
            onnx_path = _resolve_local_onnx_in_dir(src_path, args.onnx_subpath)
            out_dir = args.out_dir or (
                Path(get_build_dir()) / "llm_models" / f"{src_path.name}_litenpu" / "bundle"
            )
            tok_dir = args.tokenizer_dir or src_path
            repo_id = None
        elif "/" in src_raw and not src_raw.startswith(("/", "./", "../")):
            from litenpu.software.llm.export.onnx_exporter import download_hf_onnx_llm

            slug = src_raw.replace("/", "__") + "-ONNX"
            base_dir = Path(get_build_dir()) / "llm_models" / slug
            onnx_path = download_hf_onnx_llm(
                src_raw,
                base_dir / "src",
                onnx_subpath=args.onnx_subpath,
                hf_endpoint=args.hf_endpoint,
            )
            out_dir = args.out_dir or (base_dir / "bundle")
            tok_dir = args.tokenizer_dir or (base_dir / "src")
            repo_id = src_raw
        else:
            raise FileNotFoundError(f"ONNX model or directory not found: {src_raw}")

        opts = _build_export_options(
            args,
            lm_head_dtype=lm_mode,
            repo_id=repo_id,
            tokenizer_dir=tok_dir,
        )
        exporter.export(onnx_path, hw_cfg, out_dir, opts)
        return 0

    assert args.from_hf is not None
    exporter = create_exporter("hf")
    lm_mode = exporter.resolve_lm_head_dtype(args.lm_head_dtype)
    src_raw = str(args.from_hf)
    src_path = Path(src_raw)
    if src_path.is_dir() or "/" not in src_raw or src_raw.startswith(("/", "./", "../")):
        model_dir = src_path
        out_dir = args.out_dir or (
            Path(get_build_dir()) / "llm_models" / model_dir.name / "bundle"
        )
        repo_id = None
    else:
        from litenpu.software.llm.export.hf_exporter import download_hf_model

        slug = src_raw.replace("/", "__")
        base_dir = Path(get_build_dir()) / "llm_models" / slug
        model_dir = download_hf_model(
            src_raw, base_dir / "hf", hf_endpoint=args.hf_endpoint
        )
        out_dir = args.out_dir or (base_dir / "bundle")
        repo_id = src_raw

    opts = _build_export_options(
        args,
        lm_head_dtype=lm_mode,
        repo_id=repo_id,
        tokenizer_dir=args.tokenizer_dir,
    )
    exporter.export(model_dir, hw_cfg, out_dir, opts)
    return 0


__all__ = [
    "_parse_args",
    "build_export_arg_parser",
    "main",
]
