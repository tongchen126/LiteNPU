#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage PF1 A2.1 & A2.2 unit tests for pure-ORT multi-turn chat options.

Covers:
  * Default flag snapshot: `merge_pending_token` defaults to `True`, and ORT
    thread / spin / affinity knobs default to `None`.
  * Text multi-turn parity on a LiteNPU `mock://` rewritten bundle:
    `merge_pending_token=True` produces exact identical token stream &
    KV/position state as `merge_pending_token=False`, while eliminating 1
    standalone `M=1` pending-token forward per subsequent turn, plus undo,
    retry, stop-string rollback, eviction, and error-recovery parity.
  * Vision / 3D MRoPE + hybrid fixed-state multi-turn parity: image -> text ->
    image -> text and text -> image turns verify exact 3D MRoPE positions,
    `rope_delta`, merged embeddings, pending-token `image_token_id` safety,
    undo/retry/clear, and atomic error recovery.
  * Greedy sampling fastpath (`temperature <= 0`, `do_sample=False`,
    `top_k == 1`): bit-identical token selection vs float64 reference sampler
    across ties, post-penalty ties, negative logits, repetition penalty,
    banned/EOS tokens, boolean & additive logit masks, and special floats.
  * ORT execution-tuning options (`--ort-intra-threads`, `--ort-inter-threads`,
    `--ort-spin` / `allow_spinning`, `--cpu-affinity`): application to real
    `ort.SessionOptions` & `LitenpuOrtChatSession` plus graceful fallback on
    unsupported config entries or invalid CPU masks.
  * AST isolation check confirming pure-stdlib leaves (`common/streaming.py`,
    `common/telemetry.py`), `frontend/chat_session.py`, and `backend/ort.py`
    maintain strict dependency isolation (zero ORT/GenAI cross-imports or
    `targets` imports).
"""

from __future__ import annotations

import ast
import contextlib
import io
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from litenpu.common import HardwareConfig, HWFeature, get_build_dir
from litenpu.software.llm.backend.base import (
    OrtExecutionOptions,
    parse_cpu_affinity_spec,
    parse_ort_spin_flag,
)
from litenpu.software.llm.backend.ort import (
    OrtMultiTurnBackend,
    apply_ort_session_options,
    apply_process_cpu_affinity,
    sample_token_ort,
)
from litenpu.software.llm.frontend.chat_session import (
    BaseChatSession,
    ChatConfig,
    LitenpuOrtChatSession,
    handle_chat_command,
)
from litenpu.software.llm.frontend.cli import (
    CliLlmFrontend,
    build_unified_arg_parser,
    run_chat_cli,
)
from litenpu.software.llm.model import qwen35_vision as qv
from litenpu.software.llm.export.onnx_exporter import rewrite_onnx_llm_bundle
from test.harness.llm_fixtures import (
    build_synthetic_onnx_llm,
    ensure_mock_ort_plugin_build,
    write_minimal_hf_tokenizer,
)
from test.test_qwen35_image_input import (
    _IMAGE_PAD_ID,
    _NEXT_TOKEN_ID,
    _pattern_rgb,
    _write_tiny_bundle,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _reference_greedy_f64(
    logits: np.ndarray,
    recent_ids: list[int],
    cfg: ChatConfig,
    *,
    banned_token_ids=None,
    logit_mask=None,
) -> int:
    """Naive float64 reference implementation of logit transforms + argmax."""
    vec = np.asarray(logits, dtype=np.float64).reshape(-1).copy()
    if cfg.repetition_penalty > 1.0 and recent_ids:
        for tid in set(recent_ids[-128:]):
            itid = int(tid)
            if 0 <= itid < vec.size:
                if vec[itid] > 0.0:
                    vec[itid] /= cfg.repetition_penalty
                else:
                    vec[itid] *= cfg.repetition_penalty
    if logit_mask is not None:
        m = np.asarray(logit_mask).reshape(-1)
        if m.dtype == np.bool_:
            vec[~m] = -np.inf
        else:
            vec += m.astype(np.float64)
    if banned_token_ids:
        for tid in banned_token_ids:
            itid = int(tid)
            if 0 <= itid < vec.size:
                vec[itid] = -np.inf
    return int(np.argmax(vec))


def _spy_run_step(session: LitenpuOrtChatSession) -> list[dict]:
    calls: list[dict] = []
    original = session.backend.runner.run_step

    def spy(token_ids, past_len, states, **kwargs):
        rec = {
            "token_ids": None if token_ids is None else [int(x) for x in token_ids],
            "past_len": int(past_len),
        }
        for key in ("inputs_embeds", "position_ids", "attention_mask"):
            val = kwargs.get(key)
            rec[key] = None if val is None else np.array(val, copy=True)
        logits, next_states = original(token_ids, past_len, states, **kwargs)
        calls.append(rec)
        return logits, next_states

    session.backend.runner.run_step = spy  # type: ignore[method-assign]
    return calls


class TestChatCommonLeafAst(unittest.TestCase):
    """AST guard confirming leaf modules and backend/ort isolation boundaries."""

    def test_streaming_telemetry_leaf_and_backend_ort_isolation(self) -> None:
        llm_dir = _REPO_ROOT / "software" / "llm"

        def _collect_imports(path: Path) -> set[str]:
            rel = path.relative_to(llm_dir).with_suffix("")
            pkg_parts = ["litenpu", "software", "llm", *list(rel.parts)[:-1]]
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            mods: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mods.add(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.level and node.level > 0:
                        base = pkg_parts[: max(0, len(pkg_parts) - (node.level - 1))]
                        if node.module:
                            mods.add(".".join([*base, node.module]))
                        else:
                            for alias in node.names:
                                mods.add(".".join([*base, alias.name]))
                    elif node.module:
                        mods.add(node.module)
                        if node.module.startswith("litenpu.software.llm"):
                            for alias in node.names:
                                mods.add(f"{node.module}.{alias.name}")
            return mods

        for leaf_rel in ("common/streaming.py", "common/telemetry.py"):
            leaf_imports = _collect_imports(llm_dir / leaf_rel)
            for imp in leaf_imports:
                for forbidden in (
                    "litenpu.software.llm.model",
                    "litenpu.software.llm.backend",
                    "litenpu.software.llm.frontend",
                ):
                    self.assertFalse(
                        imp == forbidden or imp.startswith(forbidden + "."),
                        f"{leaf_rel} must not import higher layer {imp}",
                    )
                self.assertNotIn("onnxruntime", imp, f"{leaf_rel} imported {imp}")
                self.assertFalse(
                    imp == "numpy" or imp.startswith("numpy."),
                    f"{leaf_rel} must not import numpy: {imp}",
                )
                self.assertFalse(
                    imp == "targets" or imp.startswith("targets.") or ".targets" in imp,
                    f"{leaf_rel} must not import targets: {imp}",
                )

        session_imports = _collect_imports(llm_dir / "frontend" / "chat_session.py")
        for imp in session_imports:
            self.assertNotIn("onnxruntime", imp, f"frontend/chat_session.py imported {imp}")
            self.assertFalse(
                imp == "numpy" or imp.startswith("numpy."),
                f"frontend/chat_session.py must not import numpy: {imp}",
            )
            self.assertFalse(
                imp.startswith("litenpu.software.llm.backend.ort")
                or imp.startswith("litenpu.software.llm.backend.genai"),
                f"frontend/chat_session.py must not import concrete backend {imp}",
            )
            self.assertFalse(
                imp == "targets" or imp.startswith("targets.") or ".targets" in imp,
                f"frontend/chat_session.py must not import targets: {imp}",
            )

        ort_imports = _collect_imports(llm_dir / "backend" / "ort.py")
        for imp in ort_imports:
            self.assertNotIn("onnxruntime_genai", imp)
            self.assertFalse(
                imp == "litenpu.software.llm.backend.genai"
                or imp.startswith("litenpu.software.llm.backend.genai."),
                f"backend/ort.py cross-imported {imp}",
            )
            self.assertFalse(
                imp == "targets" or imp.startswith("targets.") or ".targets" in imp,
                f"backend/ort.py must not import targets: {imp}",
            )


class TestDefaultFlagsAndCli(unittest.TestCase):
    """Snapshot all defaults to guarantee unified config and CLI option preservation."""

    def test_default_config_and_parser_snapshot(self) -> None:
        cfg = ChatConfig()
        self.assertIs(cfg.merge_pending_token, True)
        self.assertEqual(cfg.temperature, 0.7)
        self.assertEqual(cfg.top_p, 0.9)
        self.assertEqual(cfg.top_k, 40)
        self.assertEqual(cfg.repetition_penalty, 1.05)
        self.assertEqual(cfg.max_new_tokens, 256)
        self.assertEqual(cfg.max_context_len, 2048)
        self.assertEqual(cfg.stop_strings, ())
        self.assertEqual(cfg.seed, 42)
        self.assertIsNone(cfg.thinking)
        self.assertIs(cfg.show_thinking, False)
        self.assertIsNone(cfg.effort)
        self.assertIsNone(cfg.reasoning_effort)
        self.assertIsNone(cfg.image_max_pixels)

        opts = OrtExecutionOptions()
        self.assertIsNone(opts.intra_op_num_threads)
        self.assertIsNone(opts.inter_op_num_threads)
        self.assertIsNone(opts.allow_spinning)
        self.assertIsNone(opts.cpu_affinity)
        self.assertTrue(opts.is_default)
        self.assertFalse(opts.has_session_overrides)

        base = ["--bundle-dir", "bundle", "--plugin", "liblitenpu_ort.so"]
        parser = build_unified_arg_parser()
        ort_defaults = parser.parse_args(base)
        self.assertEqual(ort_defaults.backend, "ort")
        self.assertIs(ort_defaults.merge_pending_token, True)
        self.assertIsNone(ort_defaults.intra_op_threads)
        self.assertIsNone(ort_defaults.inter_op_threads)
        self.assertIsNone(ort_defaults.allow_spinning)
        self.assertIsNone(ort_defaults.cpu_affinity)
        self.assertIsNone(ort_defaults.temperature)
        self.assertEqual(ort_defaults.top_p, 0.9)
        self.assertIsNone(ort_defaults.top_k)
        self.assertIsNone(ort_defaults.repetition_penalty)

        genai_defaults = parser.parse_args(["--backend", "genai", *base])
        self.assertEqual(genai_defaults.backend, "genai")
        self.assertIs(genai_defaults.merge_pending_token, True)

    def test_explicit_cli_flags_and_validation(self) -> None:
        base = ["--bundle-dir", "bundle", "--plugin", "liblitenpu_ort.so"]
        parser = build_unified_arg_parser()

        args = parser.parse_args(
            base
            + [
                "--merge-pending-token",
                "--ort-intra-threads",
                "2",
                "--ort-inter-threads",
                "3",
                "--ort-spin",
                "off",
                "--cpu-affinity",
                "0-1,3",
            ]
        )
        self.assertIs(args.merge_pending_token, True)
        self.assertEqual(args.intra_op_threads, 2)
        self.assertEqual(args.inter_op_threads, 3)
        self.assertIs(args.allow_spinning, False)
        self.assertEqual(args.cpu_affinity, "0-1,3")
        self.assertEqual(parse_cpu_affinity_spec(args.cpu_affinity), (0, 1, 3))

        # Legacy --intra-threads alias stays supported.
        legacy = parser.parse_args(base + ["--intra-threads", "4", "--ort-spin", "1"])
        self.assertEqual(legacy.intra_op_threads, 4)
        self.assertIs(legacy.allow_spinning, True)

        no_merge = parser.parse_args(base + ["--no-merge-pending-token"])
        self.assertIs(no_merge.merge_pending_token, False)

        # Verify run_chat_cli wires merge_pending_token=True by default and False with --no-merge-pending-token.
        seen_cfgs: list[ChatConfig] = []

        class _DummySession:
            def __init__(self, cfg: ChatConfig) -> None:
                self.cfg = cfg
                self.hw_dir = None
                self.bundle_dir = Path("bundle")
                self.engine = "ort"
                self.uri = "mock://"
                self.backend = type("_B", (), {"manifest": {"repo_id": "dummy"}})()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def stats(self) -> dict:
                return {
                    "template": "plain",
                    "kv_dtype": "float32",
                    "session_load_s": 0.0,
                    "thinking": False,
                    "supports_thinking": False,
                    "reasoning_effort": None,
                    "supports_reasoning_effort": False,
                    "template_mentions_reasoning_effort": False,
                    "supports_images": False,
                }

        def _capture_factory(a, cfg):
            seen_cfgs.append(cfg)
            return _DummySession(cfg)

        with contextlib.redirect_stdout(io.StringIO()):
            run_chat_cli(_capture_factory, parser, base + ["--turn", "/exit"])
            run_chat_cli(
                _capture_factory, parser, base + ["--no-merge-pending-token", "--turn", "/exit"]
            )
        self.assertEqual([c.merge_pending_token for c in seen_cfgs], [True, False])

        # Mutually exclusive --merge-pending-token + --no-merge-pending-token rejected.
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(base + ["--merge-pending-token", "--no-merge-pending-token"])
            with self.assertRaises(SystemExit):
                parser.parse_args(base + ["--ort-spin", "invalid"])

        # Parsing helpers validate edge cases cleanly.
        self.assertIs(parse_ort_spin_flag("on"), True)
        self.assertIs(parse_ort_spin_flag("0"), False)
        self.assertIsNone(parse_cpu_affinity_spec(None))
        self.assertIsNone(parse_cpu_affinity_spec("  "))
        self.assertEqual(parse_cpu_affinity_spec([3, 1, 1, 0]), (0, 1, 3))
        for bad in ("3-1", "-1", "abc", "0,,1"):
            with self.assertRaises(ValueError):
                parse_cpu_affinity_spec(bad)
        with self.assertRaises(ValueError):
            OrtExecutionOptions(intra_op_num_threads=0)
        with self.assertRaises(ValueError):
            OrtExecutionOptions(inter_op_num_threads=-2)

        # CliLlmFrontend.run rejects bad ORT flags cleanly with exit code 2 before constructing a session.
        cli = CliLlmFrontend()
        for bad_flags in (
            ["--ort-intra-threads", "0"],
            ["--ort-inter-threads", "0"],
            ["--cpu-affinity", "5-2"],
        ):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = cli.run(parser.parse_args(base + bad_flags))
            self.assertEqual(rc, 2, f"expected rc=2 for {bad_flags}, stderr={err.getvalue()}")


class TestGreedySamplingFastpath(unittest.TestCase):
    """Bit-identical greedy fastpath parity vs float64 reference sampler."""

    def test_greedy_ties_rep_penalty_banned_and_masks(self) -> None:
        rng = np.random.default_rng(123)
        state_before = rng.bit_generator.state

        cases: list[tuple[str, np.ndarray, list[int], ChatConfig, dict]] = [
            (
                "simple_tie_zero_temp",
                np.array([1.0, 5.0, 5.0, 2.0], dtype=np.float32),
                [],
                ChatConfig(temperature=0.0, repetition_penalty=1.0),
                {},
            ),
            (
                "negative_temp_is_greedy",
                np.array([-3.0, -1.0, -1.0, -2.0], dtype=np.float32),
                [],
                ChatConfig(temperature=-0.5, repetition_penalty=1.0),
                {},
            ),
            (
                "do_sample_false_overrides_positive_temp",
                np.array([0.5, 4.0, 4.0, 1.0], dtype=np.float32),
                [1],
                ChatConfig(temperature=0.9, top_k=50, top_p=0.95, repetition_penalty=1.2),
                {"do_sample": False},
            ),
            (
                "top_k_1_triggers_greedy_fastpath",
                np.array([0.5, 4.0, 4.0, 1.0], dtype=np.float32),
                [1],
                ChatConfig(temperature=0.8, top_k=1, top_p=0.95, repetition_penalty=1.2),
                {},
            ),
            (
                "exact_post_penalty_tie_prefers_lower_index_penalized",
                np.array([5.25, 5.0, 1.0], dtype=np.float32),
                [0],
                ChatConfig(temperature=0.0, repetition_penalty=1.05),
                {},
            ),
            (
                "exact_post_penalty_tie_prefers_lower_index_unpenalized",
                np.array([5.0, 5.25, 1.0], dtype=np.float32),
                [1],
                ChatConfig(temperature=0.0, repetition_penalty=1.05),
                {},
            ),
            (
                "negative_logits_rep_penalty_multiplies",
                np.array([-1.0, -2.0, -5.0], dtype=np.float32),
                [0],
                ChatConfig(temperature=0.0, repetition_penalty=3.0),
                {},
            ),
            (
                "zero_logits_tie_with_rep_penalty",
                np.array([0.0, 0.0, -1.0], dtype=np.float32),
                [0],
                ChatConfig(temperature=0.0, repetition_penalty=1.5),
                {},
            ),
            (
                "banned_eos_and_top_token",
                np.array([1.0, 9.0, 8.0, 7.0], dtype=np.float32),
                [2],
                ChatConfig(temperature=0.0, repetition_penalty=1.2),
                {"banned_token_ids": {1, 3}},
            ),
            (
                "all_tokens_banned_returns_0",
                np.array([1.0, 2.0, 3.0], dtype=np.float32),
                [2],
                ChatConfig(temperature=0.0, repetition_penalty=1.2),
                {"banned_token_ids": {0, 1, 2}},
            ),
            (
                "bool_logit_mask_with_rep_penalty",
                np.array([2.0, 6.0, 5.0, 4.0], dtype=np.float32),
                [2],
                ChatConfig(temperature=0.0, repetition_penalty=1.5),
                {"logit_mask": np.array([True, False, True, True], dtype=bool)},
            ),
            (
                "additive_float_logit_mask_with_ban",
                np.array([1.0, 2.0, 3.0, 2.5], dtype=np.float32),
                [2],
                ChatConfig(temperature=0.0, repetition_penalty=1.1),
                {"logit_mask": np.array([0.0, 1.5, -np.inf, 0.0], dtype=np.float32)},
            ),
            (
                "nan_unbanned_returns_first_nan",
                np.array([1.0, np.nan, 5.0], dtype=np.float32),
                [1],
                ChatConfig(temperature=0.0, repetition_penalty=1.2),
                {},
            ),
            (
                "nan_banned_is_overridden",
                np.array([1.0, np.nan, 5.0], dtype=np.float32),
                [1],
                ChatConfig(temperature=0.0, repetition_penalty=1.2),
                {"banned_token_ids": {1}},
            ),
            (
                "nan_masked_out_by_bool_mask",
                np.array([np.nan, 2.0, 3.0], dtype=np.float32),
                [2],
                ChatConfig(temperature=0.0, repetition_penalty=2.0),
                {"logit_mask": np.array([False, True, True], dtype=bool)},
            ),
            (
                "float16_and_int32_support",
                np.array([1, 4, 4, 2], dtype=np.int32),
                [1],
                ChatConfig(temperature=0.0, repetition_penalty=1.5),
                {},
            ),
            (
                "all_neg_inf_with_recent_and_banned",
                np.array([-np.inf, -np.inf, -np.inf], dtype=np.float32),
                [1],
                ChatConfig(temperature=0.0, repetition_penalty=1.5),
                {"banned_token_ids": {0}},
            ),
        ]

        for name, logits, recent, cfg, kw in cases:
            with self.subTest(case=name):
                orig = logits.copy()
                got = sample_token_ort(logits, recent, cfg, rng, **kw)
                ref = _reference_greedy_f64(
                    logits,
                    recent,
                    cfg,
                    banned_token_ids=kw.get("banned_token_ids"),
                    logit_mask=kw.get("logit_mask"),
                )
                self.assertEqual(got, ref, f"case={name}: got={got} != ref={ref}")
                np.testing.assert_array_equal(logits, orig, err_msg=f"{name} mutated logits")

        # Greedy fastpath must never consume RNG entropy.
        self.assertEqual(rng.bit_generator.state, state_before)

        # Mismatched logit_mask length raises ValueError.
        with self.assertRaises(ValueError):
            sample_token_ort(
                np.zeros(4, dtype=np.float32),
                [],
                ChatConfig(temperature=0.0),
                rng,
                logit_mask=np.ones(3, dtype=bool),
            )

    def test_greedy_randomized_fuzz_parity_and_stochastic_mask(self) -> None:
        fuzz_rng = np.random.default_rng(2026)
        sample_rng = np.random.default_rng(7)
        for step in range(200):
            dtype = np.float16 if (step % 3 == 0) else np.float32
            logits = fuzz_rng.uniform(-4.0, 4.0, size=256).astype(dtype)
            # Inject intentional ties on half the trials.
            if step % 2 == 0:
                hi = float(np.max(logits))
                logits[fuzz_rng.integers(0, 256, size=3)] = hi
            recent = fuzz_rng.integers(0, 256, size=int(fuzz_rng.integers(0, 40))).tolist()
            pen = 1.0 if (step % 4 == 0) else float(fuzz_rng.uniform(1.01, 1.5))
            banned = (
                None
                if (step % 3 == 0)
                else set(fuzz_rng.integers(0, 256, size=5).tolist())
            )
            lmask = None
            if step % 5 == 1:
                lmask = fuzz_rng.random(256) > 0.25
                if not np.any(lmask):
                    lmask[0] = True
            elif step % 5 == 2:
                lmask = np.zeros(256, dtype=np.float32)
                lmask[fuzz_rng.integers(0, 256, size=10)] = -np.inf

            if step % 3 == 0:
                cfg = ChatConfig(temperature=0.0, repetition_penalty=pen)
                kw = {"banned_token_ids": banned, "logit_mask": lmask}
            elif step % 3 == 1:
                cfg = ChatConfig(temperature=0.7, top_k=50, repetition_penalty=pen)
                kw = {"do_sample": False, "banned_token_ids": banned, "logit_mask": lmask}
            else:
                cfg = ChatConfig(temperature=0.7, top_k=1, repetition_penalty=pen)
                kw = {"banned_token_ids": banned, "logit_mask": lmask}

            got = sample_token_ort(logits, recent, cfg, sample_rng, **kw)
            ref = _reference_greedy_f64(
                logits, recent, cfg, banned_token_ids=banned, logit_mask=lmask
            )
            self.assertEqual(got, ref, f"fuzz step {step}: got={got} != ref={ref}")

        # Stochastic sampling path still honors banned_token_ids and logit_mask.
        stoch_cfg = ChatConfig(temperature=0.8, top_k=10, top_p=0.95, repetition_penalty=1.1)
        stoch_logits = np.array([10.0, 9.0, 2.0, 1.0, 0.5, 0.2], dtype=np.float32)
        mask = np.array([True, False, True, True, False, True], dtype=bool)
        banned_ids = {0}
        for _ in range(50):
            tid = sample_token_ort(
                stoch_logits,
                [2],
                stoch_cfg,
                sample_rng,
                banned_token_ids=banned_ids,
                logit_mask=mask,
            )
            self.assertIn(tid, {2, 3, 5})


class TestOrtExecutionOptions(unittest.TestCase):
    """ORT thread / spin / affinity option application & graceful fallback."""

    @staticmethod
    def _tiny_identity_onnx_bytes() -> bytes:
        g = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "id_graph",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
        return m.SerializeToString()

    def test_apply_ort_session_options_default_and_explicit(self) -> None:
        so_def = ort.SessionOptions()
        so_def.intra_op_num_threads = 4
        so_def.inter_op_num_threads = 1
        st_def = apply_ort_session_options(so_def, OrtExecutionOptions())
        self.assertTrue(st_def["is_default"])
        self.assertEqual(so_def.intra_op_num_threads, 4)
        self.assertEqual(so_def.inter_op_num_threads, 1)
        self.assertIsNone(st_def["allow_spinning"])
        self.assertIsNone(st_def["intra_op_thread_affinities"])
        self.assertEqual(st_def["warnings"], [])

        avail = (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else list(range(os.cpu_count() or 1))
        )
        pick_cpus = tuple(avail[: min(2, len(avail))])
        model_bytes = self._tiny_identity_onnx_bytes()

        for spin_val in (False, True):
            so = ort.SessionOptions()
            opts = OrtExecutionOptions(
                intra_op_num_threads=2,
                inter_op_num_threads=2,
                allow_spinning=spin_val,
                cpu_affinity=pick_cpus,
            )
            st = apply_ort_session_options(so, opts)
            self.assertFalse(st["is_default"])
            self.assertEqual(so.intra_op_num_threads, 2)
            self.assertEqual(so.inter_op_num_threads, 2)
            self.assertIs(st["allow_spinning"], spin_val)
            expected_worker_cpu = pick_cpus[1 % len(pick_cpus)] + 1
            self.assertEqual(st["intra_op_thread_affinities"], str(expected_worker_cpu))
            self.assertEqual(st["warnings"], [])
            # Verify ORT accepts the configured SessionOptions cleanly.
            sess = ort.InferenceSession(
                model_bytes, sess_options=so, providers=["CPUExecutionProvider"]
            )
            out = sess.run(["y"], {"x": np.array([3.5], dtype=np.float32)})[0]
            np.testing.assert_allclose(out, [3.5])

        # Single intra thread with cpu_affinity: no worker thread affinity entry needed.
        so_single = ort.SessionOptions()
        st_single = apply_ort_session_options(
            so_single,
            OrtExecutionOptions(intra_op_num_threads=1, cpu_affinity=(pick_cpus[0],)),
        )
        self.assertEqual(so_single.intra_op_num_threads, 1)
        self.assertIsNone(st_single["intra_op_thread_affinities"])
        self.assertEqual(st_single["warnings"], [])
        sess_single = ort.InferenceSession(
            model_bytes, sess_options=so_single, providers=["CPUExecutionProvider"]
        )
        self.assertEqual(float(sess_single.run(["y"], {"x": np.array([1.0], dtype=np.float32)})[0][0]), 1.0)

    def test_graceful_fallback_without_crashing(self) -> None:
        # 1. Fake SessionOptions lacking add_session_config_entry.
        class _MinimalSo:
            intra_op_num_threads = 2
            inter_op_num_threads = 1

        so_min = _MinimalSo()
        st_min = apply_ort_session_options(
            so_min,
            OrtExecutionOptions(
                intra_op_num_threads=2,
                inter_op_num_threads=2,
                allow_spinning=False,
                cpu_affinity=(0,),
            ),
            allowed_cpus={0, 1},
        )
        self.assertEqual(so_min.intra_op_num_threads, 2)
        self.assertEqual(so_min.inter_op_num_threads, 2)
        self.assertIsNone(st_min["allow_spinning"])
        self.assertGreaterEqual(len(st_min["warnings"]), 2)

        # 2. Fake SessionOptions whose add_session_config_entry raises RuntimeError.
        class _FailingSo:
            intra_op_num_threads = 2
            inter_op_num_threads = 1

            def add_session_config_entry(self, key: str, value: str) -> None:
                raise RuntimeError(f"rejected {key}={value}")

        st_fail = apply_ort_session_options(
            _FailingSo(),
            OrtExecutionOptions(allow_spinning=False, cpu_affinity=(0, 1)),
            effective_intra_threads=2,
            allowed_cpus={0, 1},
        )
        self.assertIsNone(st_fail["allow_spinning"])
        self.assertIsNone(st_fail["intra_op_thread_affinities"])
        self.assertGreaterEqual(len(st_fail["warnings"]), 3)

        # 3. Invalid / unavailable CPU IDs fall back gracefully without crashing or mutating affinity.
        prev_before = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        prev_ret, aff_st = apply_process_cpu_affinity((9999,))
        self.assertIsNone(prev_ret)
        self.assertFalse(aff_st["applied"])
        self.assertIn("unavailable", str(aff_st["warning"]))
        if prev_before is not None:
            self.assertEqual(os.sched_getaffinity(0), prev_before)

        so_bad_cpu = ort.SessionOptions()
        so_bad_cpu.intra_op_num_threads = 2
        st_bad_cpu = apply_ort_session_options(
            so_bad_cpu, OrtExecutionOptions(cpu_affinity=(9999,))
        )
        self.assertIsNone(st_bad_cpu["intra_op_thread_affinities"])
        self.assertTrue(any("unavailable" in w for w in st_bad_cpu["warnings"]))

        # 4. sched_setaffinity raising PermissionError degrades gracefully.
        if hasattr(os, "sched_setaffinity"):
            with mock.patch.object(
                os, "sched_setaffinity", side_effect=PermissionError("denied")
            ):
                prev_ret2, aff_st2 = apply_process_cpu_affinity((sorted(prev_before)[0],))
                self.assertIsNone(prev_ret2)
                self.assertFalse(aff_st2["applied"])
                self.assertIn("sched_setaffinity failed", str(aff_st2["warning"]))


def _make_causal_llm_onnx(src_onnx: Path, dst_onnx: Path) -> Path:
    """Attach a standard causal mask (`k_pos > q_pos -> -1e9`) to the synthetic LLM."""
    model = onnx.load(str(src_onnx))
    g = model.graph
    g.initializer.extend(
        [
            numpy_helper.from_array(np.array(0, dtype=np.int64), "causal_zero"),
            numpy_helper.from_array(np.array(1, dtype=np.int64), "causal_one"),
            numpy_helper.from_array(np.array([0], dtype=np.int64), "causal_axes_0"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "causal_axes_1"),
            numpy_helper.from_array(np.array([0, 1], dtype=np.int64), "causal_axes_01"),
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), "causal_zero_f"),
            numpy_helper.from_array(np.array(-1e9, dtype=np.float32), "causal_neg_inf"),
        ]
    )
    prefix_nodes = [
        helper.make_node("Shape", ["input_ids"], ["causal_in_shape"]),
        helper.make_node("Gather", ["causal_in_shape", "causal_one"], ["causal_s_len"], axis=0),
        helper.make_node("Shape", ["attention_mask"], ["causal_am_shape"]),
        helper.make_node("Gather", ["causal_am_shape", "causal_one"], ["causal_t_len"], axis=0),
        helper.make_node("Sub", ["causal_t_len", "causal_s_len"], ["causal_p_len"]),
        helper.make_node("Range", ["causal_p_len", "causal_t_len", "causal_one"], ["causal_q_1d"]),
        helper.make_node("Range", ["causal_zero", "causal_t_len", "causal_one"], ["causal_k_1d"]),
        helper.make_node("Unsqueeze", ["causal_q_1d", "causal_axes_1"], ["causal_q_2d"]),
        helper.make_node("Unsqueeze", ["causal_k_1d", "causal_axes_0"], ["causal_k_2d"]),
        helper.make_node("Greater", ["causal_k_2d", "causal_q_2d"], ["causal_future"]),
        helper.make_node(
            "Where", ["causal_future", "causal_neg_inf", "causal_zero_f"], ["causal_bias_2d"]
        ),
        helper.make_node("Unsqueeze", ["causal_bias_2d", "causal_axes_01"], ["causal_bias_4d"]),
    ]
    new_nodes = list(prefix_nodes)
    eos_suppress = np.zeros((1, 1, 256), dtype=np.float32)
    eos_suppress[0, 0, :3] = -10.0
    g.initializer.append(numpy_helper.from_array(eos_suppress, "causal_eos_suppress"))
    for node in g.node:
        if node.op_type == "Softmax":
            masked_name = f"{node.input[0]}_causal"
            new_nodes.append(
                helper.make_node("Add", [node.input[0], "causal_bias_4d"], [masked_name])
            )
            node.input[0] = masked_name
        if "logits" in node.output:
            idx = list(node.output).index("logits")
            node.output[idx] = "logits_pre_eos_bias"
            new_nodes.append(node)
            new_nodes.append(
                helper.make_node(
                    "Add", ["logits_pre_eos_bias", "causal_eos_suppress"], ["logits"]
                )
            )
            continue
        new_nodes.append(node)
    del g.node[:]
    g.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst_onnx))
    return dst_onnx


class TestTextMultiTurnPendingMerge(unittest.TestCase):
    """Text multi-turn pending token merge parity on a LiteNPU `mock://` bundle."""

    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        cls.work = Path(get_build_dir()) / "test_pf1_a2_1_a2_2_chat_opts" / "text"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.src_dir = cls.work / "src_q4"
        raw_q4_onnx = build_synthetic_onnx_llm(cls.src_dir, mode="q4_opset14")
        cls.q4_onnx = _make_causal_llm_onnx(raw_q4_onnx, cls.src_dir / "model_q4_causal.onnx")
        write_minimal_hf_tokenizer(cls.src_dir, vocab_size=256)
        cls.mock_dir = ensure_mock_ort_plugin_build()
        cls.plugin_so = cls.mock_dir / "liblitenpu_ort.so"
        cls.uri = "mock://2?features=15&onchip_kb=64"
        hw_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=65536,
            features=HWFeature.FULL,
        )
        cls.bundle_dir = cls.work / "bundle_ser_mock"
        rewrite_onnx_llm_bundle(
            cls.q4_onnx,
            hw_cfg,
            cls.bundle_dir,
            prefill_m=32,
            lm_head_dtype="keep",
            workers=2,
            parallel_profile="serial",
            num_cores=1,
        )

    def _cfg(self, *, merge_pending_token: bool = False, **overrides) -> ChatConfig:
        kw = dict(
            system_prompt="sys",
            max_new_tokens=4,
            max_context_len=512,
            temperature=0.0,
            repetition_penalty=1.05,
            merge_pending_token=merge_pending_token,
        )
        kw.update(overrides)
        return ChatConfig(**kw)

    def test_text_multi_turn_parity_and_m1_reduction(self) -> None:
        prompts = [
            "hello fpga npu",
            "tile matrix fast",
            "onnx runtime cache",
            "final verification turn",
        ]
        legacy_turns: list[dict] = []
        legacy_calls: list[list[dict]] = []
        legacy_states: list[dict] = []

        with LitenpuOrtChatSession(
            self.bundle_dir,
            self.plugin_so,
            self.uri,
            config=self._cfg(merge_pending_token=False),
            intra_op_num_threads=1,
        ) as s_leg:
            self.assertFalse(s_leg.stats()["merge_pending_token"])
            calls = _spy_run_step(s_leg)
            for msg in prompts:
                calls.clear()
                res = s_leg.send(msg, stream=False)
                self.assertNotIn("merged_pending_tokens", res)
                legacy_turns.append(res)
                legacy_calls.append(list(calls))
                legacy_states.append(
                    {
                        "cached_ids": list(s_leg.backend.cached_ids),
                        "pending_ids": list(s_leg.backend.pending_ids),
                        "kv_tokens": s_leg.kv_token_count,
                        "past_kv": {k: v.copy() for k, v in s_leg.backend.past_kv.items()},
                    }
                )

        with LitenpuOrtChatSession(
            self.bundle_dir,
            self.plugin_so,
            self.uri,
            config=self._cfg(merge_pending_token=True),
            intra_op_num_threads=1,
        ) as s_mrg:
            self.assertTrue(s_mrg.stats()["merge_pending_token"])
            calls = _spy_run_step(s_mrg)
            for idx, msg in enumerate(prompts):
                had_pending = len(s_mrg.backend.pending_ids)
                calls.clear()
                res = s_mrg.send(msg, stream=False)
                ref = legacy_turns[idx]
                ref_st = legacy_states[idx]

                # Exact token stream, response, and KV accounting parity.
                self.assertEqual(res["generated_ids"], ref["generated_ids"], f"turn {idx}")
                self.assertEqual(res["response"], ref["response"], f"turn {idx}")
                self.assertEqual(res["kv_reused_tokens"], ref["kv_reused_tokens"], f"turn {idx}")
                self.assertEqual(res["prefill_new_tokens"], ref["prefill_new_tokens"], f"turn {idx}")
                self.assertEqual(res["kv_total_tokens"], ref["kv_total_tokens"], f"turn {idx}")
                self.assertEqual(s_mrg.backend.cached_ids, ref_st["cached_ids"], f"turn {idx}")
                self.assertEqual(s_mrg.backend.pending_ids, ref_st["pending_ids"], f"turn {idx}")
                self.assertEqual(s_mrg.kv_token_count, ref_st["kv_tokens"], f"turn {idx}")
                self.assertEqual(res["merged_pending_tokens"], had_pending, f"turn {idx}")

                for k, ref_arr in ref_st["past_kv"].items():
                    self.assertEqual(s_mrg.backend.past_kv[k].shape, ref_arr.shape)
                    np.testing.assert_allclose(
                        s_mrg.backend.past_kv[k], ref_arr, rtol=1e-4, atol=1e-4
                    )

                # Turn 0 has no pending token -> same run_step count.
                # Subsequent turns with a pending token save exactly 1 standalone M=1 forward!
                if idx == 0:
                    self.assertEqual(had_pending, 0)
                    self.assertEqual(len(calls), len(legacy_calls[idx]))
                else:
                    self.assertEqual(had_pending, 1)
                    self.assertEqual(
                        len(calls),
                        len(legacy_calls[idx]) - 1,
                        f"turn {idx} expected 1 fewer run_step call (merged pending token)",
                    )
                    # Verify folded prefill received [pending_tok] + legacy_delta_ids.
                    leg_pend = legacy_calls[idx][0]["token_ids"]
                    leg_delta = legacy_calls[idx][1]["token_ids"]
                    self.assertEqual(len(leg_pend), 1)
                    self.assertEqual(calls[0]["token_ids"], leg_pend + leg_delta)
                    self.assertEqual(calls[0]["past_len"], legacy_calls[idx][0]["past_len"])

    def test_text_undo_retry_stop_and_error_recovery_with_merge(self) -> None:
        with LitenpuOrtChatSession(
            self.bundle_dir,
            self.plugin_so,
            self.uri,
            config=self._cfg(merge_pending_token=True, max_new_tokens=4),
            intra_op_num_threads=1,
        ) as session:
            r1 = session.send("hello fpga npu", stream=False)
            self.assertEqual(len(session.backend.pending_ids), 1)
            snap1_cached = list(session.backend.cached_ids)
            snap1_pending = list(session.backend.pending_ids)
            snap1_kv = {k: v.copy() for k, v in session.backend.past_kv.items()}

            r2 = session.send("tile matrix fast", stream=False)
            self.assertEqual(r2["merged_pending_tokens"], 1)
            snap2_cached = list(session.backend.cached_ids)
            snap2_pending = list(session.backend.pending_ids)
            self.assertEqual(len(snap2_pending), 1)

            # 1. Undo Turn 2 -> restores exact Turn 1 cached_ids, pending_ids, and past_kv.
            popped = session.undo()
            self.assertIsNotNone(popped)
            self.assertEqual(session.backend.cached_ids, snap1_cached)
            self.assertEqual(session.backend.pending_ids, snap1_pending)
            for k, arr in snap1_kv.items():
                np.testing.assert_array_equal(session.backend.past_kv[k], arr)

            # 2. Replay Turn 2 produces bit-identical output & state.
            r2_replay = session.send("tile matrix fast", stream=False)
            self.assertEqual(r2_replay["generated_ids"], r2["generated_ids"])
            self.assertEqual(session.backend.cached_ids, snap2_cached)
            self.assertEqual(session.backend.pending_ids, snap2_pending)

            # 3. /retry regenerates Turn 2 bit-identically.
            events: list[dict] = []
            with contextlib.redirect_stdout(io.StringIO()):
                handle_chat_command(
                    "/retry", session, stream=False, quiet_metrics=True, events=events
                )
            self.assertEqual(events[-1]["generated_ids"], r2["generated_ids"])
            self.assertEqual(session.backend.cached_ids, snap2_cached)
            self.assertEqual(session.backend.pending_ids, snap2_pending)

            # 4. Error recovery: failure during Turn 3 prefill OR decode step 1 must
            #    atomically restore pre-Turn-3 cached_ids, pending_ids, past_kv, and turns.
            snap2_kv = {k: v.copy() for k, v in session.backend.past_kv.items()}
            orig_run_step = session.backend.runner.run_step

            for fail_on_call in (1, 2):  # 1 = prefill failure, 2 = decode step 1 failure
                call_idx = {"n": 0}

                def _failing_step(*args, **kwargs):
                    call_idx["n"] += 1
                    if call_idx["n"] == fail_on_call:
                        raise RuntimeError(f"injected failure on call {fail_on_call}")
                    return orig_run_step(*args, **kwargs)

                session.backend.runner.run_step = _failing_step  # type: ignore[method-assign]
                try:
                    with self.assertRaises(RuntimeError):
                        session.send("turn three fails", stream=False)
                finally:
                    session.backend.runner.run_step = orig_run_step  # type: ignore[method-assign]

                self.assertEqual(len(session.turns), 2)
                self.assertEqual(session.backend.cached_ids, snap2_cached)
                self.assertEqual(session.backend.pending_ids, snap2_pending)
                for k, arr in snap2_kv.items():
                    np.testing.assert_array_equal(session.backend.past_kv[k], arr)

            # Recovery succeeds cleanly and still folds Turn 2's restored pending token.
            r3_ok = session.send("turn three succeeds", stream=False)
            self.assertEqual(r3_ok["merged_pending_tokens"], 1)
            self.assertEqual(len(session.turns), 3)

            # 5. Stop-string rollback on Turn 2 with merge_pending_token=True matches legacy.
            session.clear()
            stop_s = ""
            for i in range(1, len(r1["generated_ids"])):
                cand = session.backend.decode(r1["generated_ids"][i : i + 2])
                if cand:
                    stop_s = cand
                    break
            self.assertTrue(stop_s)
            session.cfg.stop_strings = (stop_s,)
            r_stop_mrg = session.send("hello fpga npu", stream=False)
            session.cfg.stop_strings = ()
            r_after_mrg = session.send("tile matrix fast", stream=False)

        with LitenpuOrtChatSession(
            self.bundle_dir,
            self.plugin_so,
            self.uri,
            config=self._cfg(merge_pending_token=False, max_new_tokens=4, stop_strings=(stop_s,)),
            intra_op_num_threads=1,
        ) as s_leg:
            r_stop_leg = s_leg.send("hello fpga npu", stream=False)
            s_leg.cfg.stop_strings = ()
            r_after_leg = s_leg.send("tile matrix fast", stream=False)

        self.assertEqual(r_stop_mrg["generated_ids"], r_stop_leg["generated_ids"])
        self.assertEqual(r_after_mrg["generated_ids"], r_after_leg["generated_ids"])

    def test_session_with_explicit_ort_execution_options_and_affinity_restore(self) -> None:
        avail = (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else list(range(os.cpu_count() or 1))
        )
        orig_aff = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        target_cpus = avail[: min(2, len(avail))]
        cpu_spec = ",".join(str(c) for c in target_cpus)

        with LitenpuOrtChatSession(
            self.bundle_dir,
            self.plugin_so,
            self.uri,
            config=self._cfg(merge_pending_token=False, max_new_tokens=2),
            intra_op_num_threads=2,
            inter_op_num_threads=1,
            allow_spinning=False,
            cpu_affinity=cpu_spec,
        ) as session:
            st = session.stats()
            self.assertIn("ort_execution", st)
            ort_exec = st["ort_execution"]
            self.assertFalse(ort_exec["is_default"])
            self.assertEqual(ort_exec["effective_intra_op_num_threads"], 2)
            self.assertEqual(ort_exec["options"]["inter_op_num_threads"], 1)
            self.assertIs(ort_exec["options"]["allow_spinning"], False)
            self.assertEqual(ort_exec["options"]["cpu_affinity"], target_cpus)
            self.assertGreaterEqual(len(ort_exec["sessions"]), 1)
            self.assertIs(ort_exec["sessions"][0]["allow_spinning"], False)
            res = session.send("hello tuned ort", stream=False)
            self.assertGreaterEqual(len(res["generated_ids"]), 1)

        # Process affinity must be restored after closing the session.
        if orig_aff is not None:
            self.assertEqual(set(os.sched_getaffinity(0)), orig_aff)


class TestVisionMropePendingMerge(unittest.TestCase):
    """Vision/MRoPE + hybrid fixed-state pending-token merge parity & rollback."""

    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        try:
            import cv2
        except ImportError:
            raise unittest.SkipTest("cv2 unavailable")
        cls.work = Path(get_build_dir()) / "test_pf1_a2_1_a2_2_chat_opts" / "vision"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.bundle, cls.image1 = _write_tiny_bundle(cls.work / "bundle")
        cls.mock_dir = ensure_mock_ort_plugin_build()
        cls.plugin_so = cls.mock_dir / "liblitenpu_ort.so"
        cls.uri = "mock://2?features=15&onchip_kb=64"

        cls.image2 = cls.work / "tiny_pattern_64x128.png"
        bgr2 = cv2.cvtColor(_pattern_rgb(64, 128), cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", bgr2)
        if not ok:
            raise RuntimeError("Failed to encode second synthetic PNG")
        encoded.tofile(str(cls.image2))

    def _open(self, *, merge_pending_token: bool, max_new_tokens: int = 2) -> LitenpuOrtChatSession:
        cfg = ChatConfig(
            system_prompt="sys",
            max_new_tokens=max_new_tokens,
            max_context_len=4096,
            temperature=0.0,
            repetition_penalty=1.0,
            merge_pending_token=merge_pending_token,
        )
        return LitenpuOrtChatSession(
            self.bundle,
            self.plugin_so,
            self.uri,
            config=cfg,
            intra_op_num_threads=1,
        )

    def test_vision_mrope_4_turn_position_and_state_parity(self) -> None:
        turns_spec = [
            ("First image.", [self.image1]),
            ("Follow up text.", None),
            ("Second image.", [self.image2]),
            ("After second image.", None),
        ]
        leg_res: list[dict] = []
        leg_calls: list[list[dict]] = []
        leg_states: list[dict] = []

        with self._open(merge_pending_token=False, max_new_tokens=2) as s_leg:
            calls = _spy_run_step(s_leg)
            for text, imgs in turns_spec:
                calls.clear()
                r = s_leg.send(text, stream=False, images=imgs)
                leg_res.append(r)
                leg_calls.append(list(calls))
                leg_states.append(
                    {
                        "cached_ids": list(s_leg.backend.cached_ids),
                        "pending_ids": list(s_leg.backend.pending_ids),
                        "mm": list(s_leg.backend.mm_token_type_ids),
                        "grids": list(s_leg.backend.cached_grids),
                        "rope_delta": int(s_leg.backend.rope_delta),
                        "kv_tokens": s_leg.kv_token_count,
                        "past_kv": {k: v.copy() for k, v in s_leg.backend.past_kv.items()},
                    }
                )

        with self._open(merge_pending_token=True, max_new_tokens=2) as s_mrg:
            calls = _spy_run_step(s_mrg)
            for idx, (text, imgs) in enumerate(turns_spec):
                calls.clear()
                r = s_mrg.send(text, stream=False, images=imgs)
                ref = leg_res[idx]
                ref_st = leg_states[idx]

                self.assertEqual(r["generated_ids"], ref["generated_ids"], f"turn {idx}")
                self.assertEqual(r["response"], ref["response"], f"turn {idx}")
                self.assertEqual(r["rope_delta"], ref["rope_delta"], f"turn {idx}")
                self.assertEqual(r["kv_reused_tokens"], ref["kv_reused_tokens"], f"turn {idx}")
                self.assertEqual(r["prefill_new_tokens"], ref["prefill_new_tokens"], f"turn {idx}")
                self.assertEqual(r["kv_total_tokens"], ref["kv_total_tokens"], f"turn {idx}")
                self.assertEqual(s_mrg.backend.cached_ids, ref_st["cached_ids"], f"turn {idx}")
                self.assertEqual(s_mrg.backend.pending_ids, ref_st["pending_ids"], f"turn {idx}")
                self.assertEqual(s_mrg.backend.mm_token_type_ids, ref_st["mm"], f"turn {idx}")
                self.assertEqual(s_mrg.backend.cached_grids, ref_st["grids"], f"turn {idx}")
                self.assertEqual(s_mrg.backend.rope_delta, ref_st["rope_delta"], f"turn {idx}")
                self.assertEqual(s_mrg.kv_token_count, ref_st["kv_tokens"], f"turn {idx}")

                # Exact KV cache arrays and close fp16 fixed hybrid states.
                for name, ref_arr in ref_st["past_kv"].items():
                    got_arr = s_mrg.backend.past_kv[name]
                    self.assertEqual(got_arr.shape, ref_arr.shape)
                    if "past_key_values" in name:
                        np.testing.assert_array_equal(got_arr, ref_arr)
                    else:
                        np.testing.assert_allclose(got_arr, ref_arr, rtol=1e-2, atol=2e-2)

                if idx == 0:
                    self.assertEqual(r["merged_pending_tokens"], 0)
                    self.assertEqual(len(calls), len(leg_calls[idx]))
                    np.testing.assert_array_equal(
                        calls[0]["position_ids"], leg_calls[idx][0]["position_ids"]
                    )
                else:
                    self.assertEqual(r["merged_pending_tokens"], 1)
                    self.assertEqual(len(calls), len(leg_calls[idx]) - 1, f"turn {idx}")
                    leg_pend_call, leg_prefill_call = leg_calls[idx][0], leg_calls[idx][1]
                    mrg_prefill_call = calls[0]
                    # Merged prefill starts at the legacy pending flush past_len.
                    self.assertEqual(mrg_prefill_call["past_len"], leg_pend_call["past_len"])
                    # 3D MRoPE position continuity: col 0 == legacy pending pos, cols 1: == legacy delta pos!
                    expected_pos = np.concatenate(
                        [leg_pend_call["position_ids"], leg_prefill_call["position_ids"]],
                        axis=2,
                    )
                    np.testing.assert_array_equal(mrg_prefill_call["position_ids"], expected_pos)
                    if imgs is not None:
                        # Turn 3 (new image): inputs_embeds col 0 is pending token embed,
                        # cols 1: are bit-identical to legacy merged image embeddings!
                        self.assertIsNone(mrg_prefill_call["token_ids"])
                        pend_emb = s_mrg.backend.runner.embed_token_ids(leg_pend_call["token_ids"])
                        expected_emb = np.concatenate(
                            [pend_emb, leg_prefill_call["inputs_embeds"]], axis=1
                        )
                        np.testing.assert_array_equal(
                            mrg_prefill_call["inputs_embeds"], expected_emb
                        )
                        np.testing.assert_array_equal(
                            mrg_prefill_call["attention_mask"],
                            leg_prefill_call["attention_mask"],
                        )
                    else:
                        self.assertEqual(
                            mrg_prefill_call["token_ids"],
                            leg_pend_call["token_ids"] + leg_prefill_call["token_ids"],
                        )

    def test_text_then_first_image_and_pending_equals_image_pad_id(self) -> None:
        # Scenario A: Text Turn 1 -> Image Turn 2 (first image introduced while pending exists).
        with self._open(merge_pending_token=False, max_new_tokens=1) as s_leg, self._open(
            merge_pending_token=True, max_new_tokens=1
        ) as s_mrg:
            leg_calls = _spy_run_step(s_leg)
            mrg_calls = _spy_run_step(s_mrg)
            s_leg.send("pure text turn 1", stream=False)
            s_mrg.send("pure text turn 1", stream=False)
            leg_calls.clear()
            mrg_calls.clear()
            r_leg = s_leg.send("Now an image.", stream=False, images=[self.image1])
            r_mrg = s_mrg.send("Now an image.", stream=False, images=[self.image1])
            self.assertEqual(r_mrg["merged_pending_tokens"], 1)
            self.assertEqual(len(mrg_calls), len(leg_calls) - 1)
            self.assertEqual(r_mrg["rope_delta"], r_leg["rope_delta"])
            self.assertEqual(s_mrg.backend.cached_ids, s_leg.backend.cached_ids)
            self.assertEqual(s_mrg.backend.mm_token_type_ids, s_leg.backend.mm_token_type_ids)
            expected_pos = np.concatenate(
                [
                    np.full((3, 1, 1), leg_calls[0]["past_len"], dtype=np.int64),
                    leg_calls[1]["position_ids"],
                ],
                axis=2,
            )
            np.testing.assert_array_equal(mrg_calls[0]["position_ids"], expected_pos)

        # Scenario B: Pathological pending token whose ID equals _IMAGE_PAD_ID before an image turn.
        with self._open(merge_pending_token=False, max_new_tokens=1) as s_leg, self._open(
            merge_pending_token=True, max_new_tokens=1
        ) as s_mrg:
            s_leg.send("turn 1", stream=False)
            s_mrg.send("turn 1", stream=False)
            s_leg.backend.pending_ids = [_IMAGE_PAD_ID]
            s_mrg.backend.pending_ids = [_IMAGE_PAD_ID]
            r_leg = s_leg.send("image turn", stream=False, images=[self.image1])
            r_mrg = s_mrg.send("image turn", stream=False, images=[self.image1])
            self.assertEqual(r_mrg["merged_pending_tokens"], 1)
            self.assertEqual(r_mrg["rope_delta"], r_leg["rope_delta"])
            self.assertEqual(s_mrg.backend.cached_ids, s_leg.backend.cached_ids)
            self.assertEqual(s_mrg.backend.mm_token_type_ids, s_leg.backend.mm_token_type_ids)

    def test_vision_undo_retry_and_error_recovery_with_merge(self) -> None:
        fixed_names = ("past_conv.0", "past_recurrent.0")
        with self._open(merge_pending_token=True, max_new_tokens=2) as session:
            r1 = session.send("First image.", stream=False, images=[self.image1])
            self.assertEqual(r1["image_count"], 1)
            r2 = session.send("Text turn.", stream=False)
            self.assertEqual(r2["merged_pending_tokens"], 1)
            state2 = {
                "cached": list(session.backend.cached_ids),
                "pending": list(session.backend.pending_ids),
                "mm": list(session.backend.mm_token_type_ids),
                "grids": list(session.backend.cached_grids),
                "rope": int(session.backend.rope_delta),
                "kv": {k: v.copy() for k, v in session.backend.past_kv.items()},
            }
            self.assertEqual(state2["pending"], [_NEXT_TOKEN_ID])

            # Turn 3 introduces second image.
            r3 = session.send("Second image.", stream=False, images=[self.image2])
            self.assertEqual(r3["merged_pending_tokens"], 1)
            self.assertEqual(len(session.backend.cached_grids), 2)
            state3_rope = int(session.backend.rope_delta)
            state3_cached = list(session.backend.cached_ids)
            state3_pending = list(session.backend.pending_ids)
            state3_kv = {k: v.copy() for k, v in session.backend.past_kv.items()}

            # /retry on Turn 3 restores Turn 2 pending token, re-folds it, and replays bit-identically.
            events: list[dict] = []
            with contextlib.redirect_stdout(io.StringIO()):
                handle_chat_command(
                    "/retry", session, stream=False, quiet_metrics=True, events=events
                )
            self.assertEqual(events[-1]["generated_ids"], r3["generated_ids"])
            self.assertEqual(events[-1]["rope_delta"], state3_rope)
            self.assertEqual(session.backend.cached_ids, state3_cached)
            self.assertEqual(session.backend.pending_ids, state3_pending)
            for k, arr in state3_kv.items():
                np.testing.assert_array_equal(session.backend.past_kv[k], arr)

            # /undo Turn 3 restores exact Turn 2 state (including pending token & fixed states).
            popped = session.undo()
            self.assertIsNotNone(popped)
            self.assertEqual(session.backend.cached_ids, state2["cached"])
            self.assertEqual(session.backend.pending_ids, state2["pending"])
            self.assertEqual(session.backend.mm_token_type_ids, state2["mm"])
            self.assertEqual(session.backend.cached_grids, state2["grids"])
            self.assertEqual(session.backend.rope_delta, state2["rope"])
            for k, arr in state2["kv"].items():
                np.testing.assert_array_equal(session.backend.past_kv[k], arr)

            # Error recovery on queued image Turn 3 (both prefill failure and decode failure):
            # restores BOTH backend state (including pending token & fixed states) AND pending_images!
            session.queue_images([self.image2])
            self.assertEqual(len(session.pending_images), 1)
            orig_run_step = session.backend.runner.run_step
            for fail_on_call in (1, 2):
                cnt = {"n": 0}

                def _boom(*args, **kwargs):
                    cnt["n"] += 1
                    if cnt["n"] == fail_on_call:
                        raise RuntimeError(f"vision turn fail {fail_on_call}")
                    return orig_run_step(*args, **kwargs)

                session.backend.runner.run_step = _boom  # type: ignore[method-assign]
                try:
                    with self.assertRaises(RuntimeError):
                        session.send("Second image.", stream=False)
                finally:
                    session.backend.runner.run_step = orig_run_step  # type: ignore[method-assign]

                self.assertEqual(len(session.pending_images), 1)
                self.assertEqual(len(session.turns), 2)
                self.assertEqual(session.backend.cached_ids, state2["cached"])
                self.assertEqual(session.backend.pending_ids, state2["pending"])
                self.assertEqual(session.backend.mm_token_type_ids, state2["mm"])
                self.assertEqual(session.backend.cached_grids, state2["grids"])
                self.assertEqual(session.backend.rope_delta, state2["rope"])
                for n in fixed_names:
                    np.testing.assert_array_equal(session.backend.past_kv[n], state2["kv"][n])

            # Retry after recovery consumes queued image and matches original Turn 3 bit-identically!
            r3_recovered = session.send("Second image.", stream=False)
            self.assertEqual(len(session.pending_images), 0)
            self.assertEqual(r3_recovered["generated_ids"], r3["generated_ids"])
            self.assertEqual(r3_recovered["rope_delta"], state3_rope)
            self.assertEqual(session.backend.cached_ids, state3_cached)
            self.assertEqual(session.backend.pending_ids, state3_pending)
            for k, arr in state3_kv.items():
                np.testing.assert_array_equal(session.backend.past_kv[k], arr)


if __name__ == "__main__":
    unittest.main()
