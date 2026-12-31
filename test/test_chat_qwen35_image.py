#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 6C tests for Qwen3.5 image input in the pure-ORT multi-turn chat demo.

Covers:
  * chat template image placeholders + text-only byte-identical behavior;
  * `--image`/`--image-max-pixels` CLI parsing and `--image` first-turn queueing;
  * `/image PATH|clear|status`, `/stats`, `/history`, `/retry` image bookkeeping;
  * truthful unsupported hints on non-vision bundles / non-chatml templates;
  * tiny vision+hybrid-decoder ORT backend: image turn followed by text turn,
    3D MRoPE positions / `rope_delta` progression, pending-token positions,
    multi-image first turn, cached vision features on rebuild, fixed-state
    undo/retry/clear, whole-turn context eviction (image kept or evicted),
    and clear budget errors when an image block cannot fit.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from litenpu.common import get_build_dir
from litenpu.software.llm.common.tokenizer import (
    ChatTemplateSpec,
    IMAGE_CONTENT_PLACEHOLDER,
    detect_chat_template,
    format_chat_prompt,
    image_unsupported_hint,
)
from litenpu.software.llm.frontend.chat_session import (
    BaseChatSession,
    ChatConfig,
    ChatImageRecord,
    HELP_TEXT,
    LitenpuOrtChatSession,
    handle_chat_command,
)
from litenpu.software.llm.frontend.cli import (
    build_unified_arg_parser,
    run_chat_cli,
)
from litenpu.software.llm.model import qwen35_vision as qv
from test.harness.llm_fixtures import ensure_mock_ort_plugin_build
from test.test_qwen35_image_input import (
    _IMAGE_PAD_ID,
    _NEXT_TOKEN_ID,
    _write_tiny_bundle,
)


_QWEN35_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is true %}"
    "{{- '<think>\\n' }}"
    "{%- else %}"
    "{{- '<think>\\n\\n</think>\\n\\n' }}"
    "{%- endif %}"
    "{%- endif %}"
)

_GEMMA_TEMPLATE = (
    "{{ bos_token }}"
    "{%- for message in messages %}"
    "{{- '<start_of_turn>' + message['role'] + '\\n' + message['content'] + '<end_of_turn>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<start_of_turn>model\\n' }}{%- endif %}"
)


def _write_bundle_dir(path: Path, template: str = _QWEN35_TEMPLATE) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": template}), encoding="utf-8"
    )
    return path


def _write_dummy_image(path: Path) -> Path:
    path.write_bytes(b"\x89PNG\r\n\x1a\nstage6c-dummy")
    return path


class _FakeImageBackend:
    """Engine-neutral backend double for chat command / CLI bookkeeping tests."""

    def __init__(self, *, supported: bool = True, reason: str | None = None) -> None:
        self.manifest = {"repo_id": "fake-vision", "estimated_vram_1x_bytes": 1024}
        self.load_s = 0.0
        self.vram_allocated_mib = None
        self.device_name = None
        self.supported = supported
        self.reason = reason or "fake backend is not a Qwen3.5 vision bundle"
        self.kv = 0
        self.rope_delta = 0
        self.images_in_kv = 0
        self.encoded_texts: list[str] = []
        self.prepared_paths: list[str] = []
        self.prefill_calls: list[dict] = []
        self.rebuild_calls: list[tuple[list[int], int]] = []
        self._records: dict[str, ChatImageRecord] = {}

    def __enter__(self):
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        pass

    def query_hw_telemetry(self):
        return None

    def encode(self, text: str) -> list[int]:
        self.encoded_texts.append(text)
        return [1] * max(1, len(text) // 8)

    def decode(self, ids: list[int]) -> str:
        return ""

    def token_to_id(self, tok_str: str) -> int | None:
        return 2

    def kv_token_count(self) -> int:
        return self.kv

    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool:
        return False

    def kv_stats(self) -> dict:
        return {
            "kv_tokens": self.kv,
            "kv_cached_tokens": self.kv,
            "kv_ram_mib": 0.0,
            "kv_dtype": "float32",
        }

    def snapshot(self):
        return (self.kv, self.rope_delta, self.images_in_kv)

    def can_rollback(self, snap) -> bool:
        return True

    def rollback(self, snap) -> None:
        self.kv = int(snap[0])
        self.rope_delta = int(snap[1])
        self.images_in_kv = int(snap[2])

    def reset(self) -> None:
        self.kv = 0
        self.rope_delta = 0
        self.images_in_kv = 0

    def rebuild_from_ids(self, full_ids: list[int], *, images=None) -> None:
        imgs = list(images or ())
        self.kv = len(full_ids) + 3 * len(imgs)
        self.images_in_kv = len(imgs)
        self.rope_delta = -2 if imgs else 0
        self.rebuild_calls.append((list(full_ids), len(imgs)))

    def on_sampling_updated(self) -> None:
        pass

    def image_support(self) -> dict:
        if not self.supported:
            return {"supported": False, "reason": self.reason}
        return {"supported": True, "reason": None, "max_pixels": 65536, "vision_model": "fake.onnx"}

    def prepare_images(self, images, *, max_pixels=None):
        if not self.supported:
            raise ValueError(image_unsupported_hint(self.reason))
        out: list[ChatImageRecord] = []
        for item in images:
            if isinstance(item, ChatImageRecord):
                rec = self._records.get(item.path)
                if rec is not None:
                    out.append(rec)
                    continue
                if not Path(item.path).is_file():
                    raise FileNotFoundError(f"Image file not found: {item.path}")
            p = Path(item.path if isinstance(item, ChatImageRecord) else item)
            if not p.is_file():
                raise FileNotFoundError(f"Image file not found: {p}")
            rec = self._records.get(str(p))
            if rec is None:
                rec = ChatImageRecord(
                    path=str(p),
                    orig_height=64,
                    orig_width=64,
                    resized_height=64,
                    resized_width=64,
                    grid_h=4,
                    grid_w=4,
                    grid_thw=(1, 4, 4),
                    visual_tokens=4,
                    max_pixels_used=int(max_pixels or 65536),
                    feature_key=f"fake:{p}",
                )
                self._records[str(p)] = rec
            if str(p) not in self.prepared_paths:
                self.prepared_paths.append(str(p))
            out.append(rec)
        return out

    def expanded_token_count(self, base_ids, images) -> int:
        return len(base_ids) + 3 * len(list(images))

    def image_stats(self) -> dict:
        return {
            "rope_delta": int(self.rope_delta),
            "has_images": bool(self.images_in_kv),
            "images_in_kv": int(self.images_in_kv),
            "image_tokens_in_kv": int(self.images_in_kv) * 4,
            "cached_image_grids": [[1, 4, 4]] * int(self.images_in_kv),
        }

    def prefill_and_decode(self, delta_ids, *, stop_strings, stream, images=None):
        imgs = list(images or ())
        expanded = len(delta_ids) + 3 * len(imgs)
        self.prefill_calls.append({"delta_ids": list(delta_ids), "images": imgs})
        self.kv += expanded + 2
        if imgs:
            self.rope_delta = -2
            self.images_in_kv += len(imgs)
        result = {
            "response": "ok",
            "generated_ids": [10, 11],
            "kv_reused_tokens": 0,
            "prefill_new_tokens": expanded,
            "ttft_s": 0.01,
            "decode_steps": 1,
            "decode_s": 0.01,
            "interrupted": False,
            "stopped_by_eos": True,
        }
        if imgs or self.images_in_kv:
            result["rope_delta"] = int(self.rope_delta)
        return result


class _FakeChatSession(BaseChatSession):
    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str,
        *,
        config: ChatConfig | None = None,
        backend: _FakeImageBackend | None = None,
    ) -> None:
        self._fake_backend = backend if backend is not None else _FakeImageBackend()
        super().__init__(
            bundle_dir,
            plugin_so,
            uri,
            engine="fake",
            backend=self._fake_backend,
            config=config if config is not None else ChatConfig(),
        )


class TestChatImageCommandsAndTemplates(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(get_build_dir()) / "test_chat_qwen35_image" / "commands"
        root.mkdir(parents=True, exist_ok=True)
        self._td = tempfile.TemporaryDirectory(dir=str(root))
        self.tmp = Path(self._td.name)
        self.bundle = _write_bundle_dir(self.tmp / "bundle")
        self.img1 = _write_dummy_image(self.tmp / "one.png")
        self.img2 = _write_dummy_image(self.tmp / "two.png")

    def tearDown(self) -> None:
        self._td.cleanup()

    def _session(
        self,
        *,
        template: str = _QWEN35_TEMPLATE,
        backend: _FakeImageBackend | None = None,
        cfg: ChatConfig | None = None,
    ) -> BaseChatSession:
        bundle = _write_bundle_dir(self.tmp / "bundle_tpl", template)
        return _FakeChatSession(
            bundle,
            self.tmp / "liblitenpu_ort.so",
            "mock://",
            config=cfg if cfg is not None else ChatConfig(max_new_tokens=2, max_context_len=4096),
            backend=backend if backend is not None else _FakeImageBackend(),
        )

    def _run_cmd(self, line: str, session: BaseChatSession, events: list[dict]) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            keep = handle_chat_command(
                line, session, stream=False, quiet_metrics=True, events=events
            )
        self.assertIs(keep, True)
        return out.getvalue()

    def test_parser_image_args_and_invalid_max_pixels(self) -> None:
        parser = build_unified_arg_parser()
        base = ["--bundle-dir", str(self.bundle), "--plugin", str(self.tmp / "p.so")]
        defaults = parser.parse_args(base)
        self.assertIsNone(defaults.image)
        self.assertIsNone(defaults.image_max_pixels)
        args = parser.parse_args(
            base
            + ["--image", str(self.img1), "--image", str(self.img2), "--image-max-pixels", "1048576"]
        )
        self.assertEqual(args.image, [str(self.img1), str(self.img2)])
        self.assertEqual(args.image_max_pixels, 1048576)
        with self.assertRaises(ValueError):
            ChatConfig(image_max_pixels=0)
        self.assertEqual(ChatConfig(image_max_pixels=1024).image_max_pixels, 1024)

        factory_called = {"v": False}

        def _factory(a, cfg):
            factory_called["v"] = True
            return _FakeChatSession(self.bundle, self.tmp / "p.so", "mock://", config=cfg)

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = run_chat_cli(_factory, parser, base + ["--image-max-pixels", "0"])
        self.assertEqual(rc, 2)
        self.assertIn("image_max_pixels", err.getvalue())
        self.assertFalse(factory_called["v"])

    def test_help_text_lists_image_command(self) -> None:
        self.assertIn("/image", HELP_TEXT)
        self.assertIn("clear", HELP_TEXT)
        self.assertIn("status", HELP_TEXT)

    def test_template_image_placeholders_and_text_unchanged(self) -> None:
        spec = ChatTemplateSpec(
            "chatml", "<|im_end|>", ("<|im_end|>", "<|im_start|>"), supports_thinking=True
        )
        base_first = (
            "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        self.assertEqual(spec.format_first_turn("SYS", "hi"), base_first)
        with_img = spec.format_first_turn("SYS", "hi", num_images=2)
        self.assertEqual(
            with_img,
            base_first.replace(
                "<|im_start|>user\nhi<|im_end|>",
                f"<|im_start|>user\n{IMAGE_CONTENT_PLACEHOLDER * 2}hi<|im_end|>",
            ),
        )
        base_next = (
            "<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )
        self.assertEqual(spec.format_next_turn("next", prev_closed=False), base_next)
        next_img = spec.format_next_turn("next", prev_closed=False, num_images=1)
        self.assertEqual(
            next_img,
            f"<|im_end|>\n<|im_start|>user\n{IMAGE_CONTENT_PLACEHOLDER}next<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        self.assertEqual(
            spec.render_full_history("SYS", [("hi", "A1")], "next"),
            spec.render_full_history(
                "SYS", [("hi", "A1")], "next", turn_image_counts=[0], next_image_count=0
            ),
        )
        rendered = spec.render_full_history(
            "SYS",
            [("hi", "A1"), ("q2", "A2")],
            "q3",
            turn_image_counts=[1, 0],
            next_image_count=2,
        )
        self.assertEqual(rendered.count(IMAGE_CONTENT_PLACEHOLDER), 3)
        self.assertLess(rendered.index(IMAGE_CONTENT_PLACEHOLDER), rendered.index("hi"))
        self.assertIn(f"user\n{IMAGE_CONTENT_PLACEHOLDER * 2}q3<|im_end|>", rendered)
        with self.assertRaises(ValueError):
            spec.format_first_turn("SYS", "hi", num_images=-1)
        with self.assertRaises(ValueError):
            spec.render_full_history(
                "SYS", [("hi", "a")], turn_image_counts=[0, 1]
            )

        for family in ("gemma", "deepseek", "llama3", "zephyr", "plain"):
            other = ChatTemplateSpec(family, None, ())
            self.assertEqual(other.format_first_turn("SYS", "hi", num_images=0), other.format_first_turn("SYS", "hi"))
            with self.assertRaises(ValueError):
                other.format_first_turn("SYS", "hi", num_images=1)

        # common.tokenizer shared prompt formatter re-exports the same placeholder constant.
        qwen_bundle = _write_bundle_dir(self.tmp / "fmt", _QWEN35_TEMPLATE)
        prompt = format_chat_prompt("hi", qwen_bundle, num_images=1)
        self.assertIn(IMAGE_CONTENT_PLACEHOLDER + "hi", prompt)

    def test_unsupported_model_image_command_and_send_no_mutation(self) -> None:
        backend = _FakeImageBackend(supported=False)
        session = self._session(backend=backend)
        events: list[dict] = []
        cap = session.image_capability()
        self.assertFalse(cap["supported"])
        self.assertIn("not a Qwen3.5 vision bundle", cap["reason"])

        out = self._run_cmd(f"/image {self.img1}", session, events)
        self.assertIn("unsupported", out)
        self.assertIn("pending images", out)
        self.assertEqual(len(session.pending_images), 0)
        self.assertFalse(events[-1]["supported"])
        self.assertEqual(events[-1]["pending_image_count"], 0)

        out = self._run_cmd("/image", session, events)
        self.assertIn("unsupported", out)
        self.assertEqual(events[-1]["action"], "status")
        self.assertFalse(events[-1]["supported"])

        st = session.stats()
        self.assertFalse(st["supports_images"])
        self.assertFalse(st["image_capability"]["supported"])
        self.assertEqual(st["pending_image_count"], 0)
        self.assertEqual(st["rope_delta"], 0)

        with self.assertRaises(ValueError) as ctx:
            session.send("hello", stream=False, images=[self.img1])
        self.assertIn("unsupported", str(ctx.exception))
        self.assertEqual(session.backend.kv_token_count(), 0)
        # Text-only still works normally.
        res = session.send("hello", stream=False)
        self.assertEqual(res["response"], "ok")
        self.assertEqual(len(session.turns), 1)

        # /image clear is harmless on unsupported models.
        out = self._run_cmd("/image clear", session, events)
        self.assertIn("Cleared 0 pending image(s)", out)

    def test_supported_image_queue_status_stats_send_retry_history(self) -> None:
        backend = _FakeImageBackend(supported=True)
        session = self._session(backend=backend)
        events: list[dict] = []

        out = self._run_cmd(f"/image {self.img1} {self.img2}", session, events)
        self.assertIn("Queued image 1/2", out)
        self.assertIn("Queued image 2/2", out)
        self.assertEqual(len(session.pending_images), 2)
        self.assertEqual(events[-1]["pending_image_count"], 2)
        self.assertEqual(
            [img["path"] for img in events[-1]["images"]], [str(self.img1), str(self.img2)]
        )
        self.assertEqual(events[-1]["images"][0]["visual_tokens"], 4)

        out = self._run_cmd("/image status", session, events)
        self.assertIn("image input = supported", out)
        self.assertIn("pending_images=2", out)
        self.assertIn("visual_tokens=4", out)

        st = session.stats()
        self.assertTrue(st["supports_images"])
        self.assertEqual(st["pending_image_count"], 2)
        self.assertEqual(len(st["pending_images"]), 2)
        self.assertEqual(st["pending_images"][0]["grid_thw"], [1, 4, 4])

        res = session.send("look at these", stream=False)
        self.assertEqual(res["image_count"], 2)
        self.assertEqual(res["image_tokens"], 8)
        self.assertEqual(res["image_grids"], [[1, 4, 4], [1, 4, 4]])
        self.assertEqual([img["path"] for img in res["images"]], [str(self.img1), str(self.img2)])
        self.assertEqual(res["rope_delta"], -2)
        self.assertEqual(len(session.pending_images), 0)
        self.assertEqual(len(backend.prefill_calls[-1]["images"]), 2)
        self.assertEqual(len(session.turns), 1)
        self.assertEqual(session.turns[0].image_count, 2)
        self.assertEqual(session.turns[0].image_tokens, 8)

        out = self._run_cmd("/history", session, events)
        self.assertIn("Images:", out)
        self.assertIn(str(self.img1), out)
        self.assertIn("visual_tokens=4", out)

        out = self._run_cmd("/stats", session, events)
        st = events[-1]["stats"]
        self.assertEqual(st["image_turn_count"], 1)
        self.assertEqual(st["total_images"], 2)
        self.assertEqual(st["total_image_tokens"], 8)
        self.assertEqual(st["images_in_kv"], 2)
        self.assertEqual(st["rope_delta"], -2)
        self.assertEqual(st["pending_image_count"], 0)
        self.assertIn("rope_delta", out)

        # /retry re-sends the popped image turn with its original images.
        events = []
        out = self._run_cmd("/retry", session, events)
        retry_res = events[-1]
        self.assertEqual(retry_res["image_count"], 2)
        self.assertEqual([img["path"] for img in retry_res["images"]], [str(self.img1), str(self.img2)])
        self.assertEqual(len(session.turns), 1)
        self.assertEqual(session.turns[0].image_count, 2)
        self.assertIn("Assistant >", out)

        # Missing file is atomic: existing pending queue is unchanged.
        out = self._run_cmd(f"/image {self.img1}", session, events)
        self.assertEqual(len(session.pending_images), 1)
        out = self._run_cmd(f"/image {self.tmp / 'missing.png'}", session, events)
        self.assertIn("Failed to queue image", out)
        self.assertEqual(len(session.pending_images), 1)
        self.assertEqual(events[-1]["pending_image_count"], 1)

        out = self._run_cmd("/image clear", session, events)
        self.assertIn("Cleared 1 pending image(s)", out)
        self.assertEqual(len(session.pending_images), 0)

        # /clear also resets pending images and multimodal KV metadata.
        self._run_cmd(f"/image {self.img1}", session, events)
        self._run_cmd("/clear", session, events)
        self.assertEqual(len(session.pending_images), 0)
        self.assertEqual(session.stats()["pending_image_count"], 0)
        self.assertEqual(backend.kv, 0)
        self.assertEqual(backend.rope_delta, 0)

    def test_pending_images_preserved_when_capability_unavailable(self) -> None:
        backend = _FakeImageBackend(supported=True)
        session = self._session(backend=backend)
        queued = session.queue_images([self.img1])
        self.assertEqual(len(queued), 1)
        self.assertEqual(len(session.pending_images), 1)
        backend.supported = False
        with self.assertRaises(ValueError) as ctx:
            session.send("describe", stream=False)
        self.assertIn("unsupported", str(ctx.exception))
        self.assertEqual(len(session.pending_images), 1)
        self.assertEqual(session.pending_images[0].path, str(self.img1))
        self.assertEqual(backend.prefill_calls, [])

    def test_non_chatml_template_rejects_image_input(self) -> None:
        backend = _FakeImageBackend(supported=True)
        session = self._session(template=_GEMMA_TEMPLATE, backend=backend)
        cap = session.image_capability()
        self.assertFalse(cap["supported"])
        self.assertIn("chatml", cap["reason"])
        events: list[dict] = []
        out = self._run_cmd(f"/image {self.img1}", session, events)
        self.assertIn("unsupported", out)
        self.assertEqual(len(session.pending_images), 0)
        with self.assertRaises(ValueError):
            session.send("hi", stream=False, images=[self.img1])

    def test_run_chat_cli_initial_image_and_turn_events(self) -> None:
        parser = build_unified_arg_parser()
        base = ["--bundle-dir", str(self.bundle), "--plugin", str(self.tmp / "p.so")]
        backend = _FakeImageBackend(supported=True)
        json_path = self.tmp / "report.json"
        factory = lambda args, cfg: _FakeChatSession(  # noqa: E731
            args.bundle_dir, args.plugin, args.uri, config=cfg, backend=backend
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = run_chat_cli(
                factory,
                parser,
                base
                + [
                    "--image",
                    str(self.img1),
                    "--turn",
                    "/stats",
                    "--turn",
                    "what is in the image?",
                    "--json-out",
                    str(json_path),
                ],
            )
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("images=supported", text)
        self.assertIn("Queued --image 1/1", text)
        report = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertTrue(report["final_stats"]["supports_images"])
        stats_events = [e for e in report["events"] if e.get("command") == "/stats"]
        self.assertEqual(len(stats_events), 1)
        self.assertEqual(stats_events[0]["stats"]["pending_image_count"], 1)
        self.assertEqual(stats_events[0]["stats"]["pending_images"][0]["path"], str(self.img1))
        turn_events = [e for e in report["events"] if "generated_ids" in e]
        self.assertEqual(len(turn_events), 1)
        ev = turn_events[0]
        self.assertEqual(ev["image_count"], 1)
        self.assertEqual(ev["image_tokens"], 4)
        self.assertEqual(ev["image_grids"], [[1, 4, 4]])
        self.assertEqual(ev["rope_delta"], -2)
        self.assertEqual(ev["images"][0]["path"], str(self.img1))
        self.assertEqual(report["final_stats"]["image_turn_count"], 1)
        self.assertEqual(report["final_stats"]["pending_image_count"], 0)
        self.assertEqual(report["final_stats"]["rope_delta"], -2)

        # Scripted `/image` then prompt also works without --image.
        backend2 = _FakeImageBackend(supported=True)
        json_path2 = self.tmp / "report2.json"
        factory2 = lambda args, cfg: _FakeChatSession(  # noqa: E731
            args.bundle_dir, args.plugin, args.uri, config=cfg, backend=backend2
        )
        with contextlib.redirect_stdout(io.StringIO()):
            rc2 = run_chat_cli(
                factory2,
                parser,
                base
                + [
                    "--turn",
                    f"/image {self.img2}",
                    "--turn",
                    "/image clear",
                    "--turn",
                    f"/image {self.img2}",
                    "--turn",
                    "describe",
                    "--json-out",
                    str(json_path2),
                ],
            )
        self.assertEqual(rc2, 0)
        report2 = json.loads(json_path2.read_text(encoding="utf-8"))
        self.assertEqual(report2["final_stats"]["image_turn_count"], 1)
        self.assertEqual(report2["final_stats"]["total_images"], 1)
        queue_events = [
            e for e in report2["events"] if e.get("command") == "/image" and e.get("action") == "queue"
        ]
        self.assertEqual(len(queue_events), 2)

    def test_run_chat_cli_unsupported_image_exits_truthfully(self) -> None:
        parser = build_unified_arg_parser()
        base = ["--bundle-dir", str(self.bundle), "--plugin", str(self.tmp / "p.so")]
        backend = _FakeImageBackend(supported=False)
        json_path = self.tmp / "report_bad.json"
        factory = lambda args, cfg: _FakeChatSession(  # noqa: E731
            args.bundle_dir, args.plugin, args.uri, config=cfg, backend=backend
        )
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = run_chat_cli(
                factory,
                parser,
                base
                + [
                    "--image",
                    str(self.img1),
                    "--turn",
                    "should not run",
                    "--json-out",
                    str(json_path),
                ],
            )
        self.assertEqual(rc, 2)
        self.assertIn("unsupported", out.getvalue() + err.getvalue())
        report = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertFalse(report["events"][0]["supported"])
        self.assertEqual(report["events"][0]["command"], "--image")
        self.assertEqual(len(backend.prefill_calls), 0)
        self.assertFalse(report["final_stats"]["supports_images"])


class TestOrtChatQwen35Image(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        try:
            import cv2  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("cv2 unavailable")
        cls.work = Path(get_build_dir()) / "test_chat_qwen35_image" / "ort"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.bundle, cls.image_path = _write_tiny_bundle(cls.work / "bundle")
        cls.mock_dir = ensure_mock_ort_plugin_build()
        cls.plugin_so = cls.mock_dir / "liblitenpu_ort.so"
        cls.uri = "mock://2?features=15&onchip_kb=64"

        # Second smaller image (grid [1, 2, 4], 2 visual tokens).
        import cv2

        from test.test_qwen35_image_input import _pattern_rgb

        cls.second_image_path = cls.work / "tiny_pattern_32x64.png"
        bgr2 = cv2.cvtColor(_pattern_rgb(32, 64), cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", bgr2)
        if not ok:
            raise RuntimeError("Failed to encode second synthetic PNG")
        encoded.tofile(str(cls.second_image_path))

        # Third larger image (grid [1, 4, 8], 8 visual tokens) for later-image MRoPE tests.
        cls.third_image_path = cls.work / "tiny_pattern_64x128.png"
        bgr3 = cv2.cvtColor(_pattern_rgb(64, 128), cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", bgr3)
        if not ok:
            raise RuntimeError("Failed to encode third synthetic PNG")
        encoded.tofile(str(cls.third_image_path))

    def _cfg(self, **overrides) -> ChatConfig:
        kw = dict(
            system_prompt="sys",
            max_new_tokens=2,
            max_context_len=4096,
            temperature=0.0,
            repetition_penalty=1.0,
            merge_pending_token=False,
        )
        kw.update(overrides)
        return ChatConfig(**kw)

    def _open(self, *, bundle: Path | None = None, cfg: ChatConfig | None = None) -> LitenpuOrtChatSession:
        return LitenpuOrtChatSession(
            bundle if bundle is not None else self.bundle,
            self.plugin_so,
            self.uri,
            config=cfg if cfg is not None else self._cfg(),
            intra_op_num_threads=1,
        )

    def _expected_prompt(
        self, session: LitenpuOrtChatSession, text: str, *, num_images: int
    ) -> tuple[list[int], qv.ExpandedPrompt, np.ndarray, int]:
        rendered = session.model_adapter.render_first_turn(
            session.cfg.system_prompt,
            text,
            enable_thinking=bool(session.cfg.thinking),
            num_images=num_images,
        )
        base_ids = session.backend.encode(rendered)
        vcfg = qv.load_vision_processor_config(self.bundle, session.backend.manifest)
        if num_images:
            paths = [self.image_path, self.second_image_path][:num_images]
            pres = [
                qv.preprocess_image(p, config=vcfg, max_pixels=session.cfg.image_max_pixels)
                for p in paths
            ]
            grids = np.concatenate([p.image_grid_thw for p in pres], axis=0)
        else:
            grids = np.zeros((0, 3), dtype=np.int64)
        expanded = qv.expand_image_placeholders(
            base_ids,
            grids,
            image_token_id=_IMAGE_PAD_ID,
            spatial_merge_size=vcfg.merge_size,
        )
        pos, delta = qv.build_mrope_position_ids(
            expanded.input_ids,
            expanded.mm_token_type_ids,
            grids,
            spatial_merge_size=vcfg.merge_size,
        )
        return base_ids, expanded, pos, delta

    def _spy_run_step(self, session: LitenpuOrtChatSession) -> list[dict]:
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

    def test_image_turn_then_text_turn_positions_rope_delta_and_pending(self) -> None:
        with self._open() as session:
            calls = self._spy_run_step(session)
            base_ids, expanded, expected_pos, expected_delta = self._expected_prompt(
                session, "Describe this image.", num_images=1
            )
            self.assertEqual(base_ids.count(_IMAGE_PAD_ID), 1)
            res1 = session.send("Describe this image.", stream=False, images=[self.image_path])
            self.assertEqual(res1["response"], "cc")
            self.assertEqual(res1["generated_ids"], [_NEXT_TOKEN_ID, _NEXT_TOKEN_ID])
            self.assertEqual(res1["image_count"], 1)
            self.assertEqual(res1["image_tokens"], 4)
            self.assertEqual(res1["image_grids"], [[1, 4, 4]])
            self.assertEqual(res1["rope_delta"], expected_delta)
            self.assertEqual(res1["text_prompt_tokens"], len(base_ids))
            self.assertEqual(res1["prefill_new_tokens"], expanded.seq_len)
            self.assertEqual(res1["kv_reused_tokens"], 0)
            self.assertEqual(res1["image_token_spans"], [list(s) for s in expanded.image_token_spans])
            self.assertEqual(
                res1["images"][0]["path"], str(self.image_path)
            )

            self.assertEqual(len(calls), 2)  # prefill + one decode step (last token pending)
            prefill = calls[0]
            self.assertIsNone(prefill["token_ids"])
            self.assertEqual(prefill["past_len"], 0)
            self.assertEqual(prefill["position_ids"].shape, (3, 1, expanded.seq_len))
            np.testing.assert_array_equal(prefill["position_ids"][:, 0, :], expected_pos)
            self.assertEqual(prefill["inputs_embeds"].shape, (1, expanded.seq_len, 8))
            np.testing.assert_array_equal(
                prefill["attention_mask"],
                np.ones((1, expanded.seq_len), dtype=np.int64),
            )
            self.assertIsNotNone(session.backend.runner.vision_encoder)
            expected_embeds = qv.merge_image_embeddings(
                session.backend.runner.embed_token_ids(expanded.input_ids.tolist()),
                session.backend.cached_image_features,
                expanded.input_ids,
                image_token_id=_IMAGE_PAD_ID,
            )
            np.testing.assert_allclose(prefill["inputs_embeds"], expected_embeds, rtol=0, atol=1e-6)
            dec1 = calls[1]
            self.assertEqual(dec1["token_ids"], [_NEXT_TOKEN_ID])
            self.assertEqual(dec1["past_len"], expanded.seq_len)
            self.assertEqual(dec1["position_ids"].shape, (3, 1, 1))
            np.testing.assert_array_equal(
                dec1["position_ids"],
                np.full((3, 1, 1), expanded.seq_len + expected_delta, dtype=np.int64),
            )
            self.assertEqual(session.backend.cached_ids, expanded.input_ids.tolist() + [_NEXT_TOKEN_ID])
            self.assertEqual(session.backend.pending_ids, [_NEXT_TOKEN_ID])
            self.assertEqual(session.backend.rope_delta, expected_delta)
            self.assertEqual(session.backend.cached_grids, [(1, 4, 4)])
            self.assertEqual(len(session.backend.mm_token_type_ids), len(session.backend.cached_ids))

            # Text-only follow-up must use past_len + rope_delta for pending, prefill and decode.
            calls.clear()
            next_text = session.model_adapter.render_next_turn(
                "hello again", prev_closed=False, enable_thinking=False, num_images=0
            )
            delta_ids = session.backend.encode(next_text)
            res2 = session.send("hello again", stream=False)
            self.assertEqual(res2["generated_ids"], [_NEXT_TOKEN_ID, _NEXT_TOKEN_ID])
            self.assertEqual(res2["rope_delta"], expected_delta)
            self.assertEqual(res2["prefill_new_tokens"], len(delta_ids))
            self.assertEqual(res2["kv_reused_tokens"], expanded.seq_len + 2)
            self.assertNotIn("image_count", res2)
            self.assertEqual(len(calls), 3)
            pending_flush, delta_prefill, decode_step = calls
            self.assertEqual(pending_flush["token_ids"], [_NEXT_TOKEN_ID])
            self.assertEqual(pending_flush["past_len"], expanded.seq_len + 1)
            np.testing.assert_array_equal(
                pending_flush["position_ids"],
                np.full((3, 1, 1), expanded.seq_len + 1 + expected_delta, dtype=np.int64),
            )
            self.assertEqual(delta_prefill["token_ids"], delta_ids)
            self.assertEqual(delta_prefill["past_len"], expanded.seq_len + 2)
            self.assertEqual(delta_prefill["position_ids"].shape, (3, 1, len(delta_ids)))
            base_pos = np.arange(
                expanded.seq_len + 2, expanded.seq_len + 2 + len(delta_ids), dtype=np.int64
            ) + expected_delta
            for axis in range(3):
                np.testing.assert_array_equal(delta_prefill["position_ids"][axis, 0], base_pos)
            self.assertEqual(decode_step["token_ids"], [_NEXT_TOKEN_ID])
            self.assertEqual(decode_step["past_len"], expanded.seq_len + 2 + len(delta_ids))
            np.testing.assert_array_equal(
                decode_step["position_ids"],
                np.full(
                    (3, 1, 1),
                    expanded.seq_len + 2 + len(delta_ids) + expected_delta,
                    dtype=np.int64,
                ),
            )
            self.assertEqual(session.backend.cached_grids, [(1, 4, 4)])
            self.assertEqual(session.backend.rope_delta, expected_delta)
            st = session.stats()
            self.assertEqual(st["rope_delta"], expected_delta)
            self.assertEqual(st["images_in_kv"], 1)
            self.assertEqual(st["image_tokens_in_kv"], 4)

    def test_later_image_turn_recomputes_full_mrope(self) -> None:
        cfg = self._cfg(max_new_tokens=1)
        with self._open(cfg=cfg) as session:
            calls = self._spy_run_step(session)
            r1 = session.send("First image.", stream=False, images=[self.image_path])
            self.assertEqual(r1["image_grids"], [[1, 4, 4]])
            delta1 = r1["rope_delta"]
            self.assertEqual(session.backend.pending_ids, [_NEXT_TOKEN_ID])
            self.assertEqual(session.backend.cached_grids, [(1, 4, 4)])

            # Text turn after image: positions use len(prefix) + rope_delta.
            calls.clear()
            r2 = session.send("hello again", stream=False)
            self.assertEqual(r2["rope_delta"], delta1)
            self.assertEqual(len(calls), 2)  # pending flush + text delta prefill
            self.assertEqual(session.backend.pending_ids, [_NEXT_TOKEN_ID])
            self.assertEqual(session.backend.cached_grids, [(1, 4, 4)])

            pre_cached = list(session.backend.cached_ids)
            pre_mm = list(session.backend.mm_token_type_ids)
            calls.clear()
            # Third turn has a new image: backend recomputes full-sequence 3D MRoPE.
            next_text = session.model_adapter.render_next_turn(
                "Second image.",
                prev_closed=session.backend.prev_turn_closed(session.turn_end_tok_id),
                enable_thinking=False,
                num_images=1,
            )
            delta3_base = session.backend.encode(next_text)
            vcfg = qv.load_vision_processor_config(self.bundle, session.backend.manifest)
            pre2 = qv.preprocess_image(self.third_image_path, config=vcfg)
            self.assertEqual(pre2.image_grid_thw.tolist(), [[1, 4, 8]])
            exp3 = qv.expand_image_placeholders(
                delta3_base,
                pre2.image_grid_thw,
                image_token_id=_IMAGE_PAD_ID,
                spatial_merge_size=vcfg.merge_size,
            )
            flush_tok = [_NEXT_TOKEN_ID]
            full_ids = pre_cached + flush_tok + exp3.input_ids.tolist()
            full_mm = pre_mm + [0] + exp3.mm_token_type_ids.tolist()
            full_grids = np.asarray([(1, 4, 4), (1, 4, 8)], dtype=np.int64)
            expected_full_pos, expected_new_delta = qv.build_mrope_position_ids(
                full_ids,
                full_mm,
                full_grids,
                spatial_merge_size=vcfg.merge_size,
            )
            kv_reused = len(pre_cached) + 1
            expected_delta_pos = expected_full_pos[:, kv_reused:]
            r3 = session.send("Second image.", stream=False, images=[self.third_image_path])
            self.assertEqual(r3["image_count"], 1)
            self.assertEqual(r3["image_tokens"], 8)
            self.assertEqual(r3["image_grids"], [[1, 4, 8]])
            self.assertNotEqual(expected_new_delta, delta1)
            self.assertEqual(r3["rope_delta"], expected_new_delta)
            self.assertEqual(r3["prefill_new_tokens"], exp3.seq_len)
            self.assertEqual(r3["kv_reused_tokens"], kv_reused)
            self.assertEqual(len(calls), 2)
            pending_flush, new_image_prefill = calls
            self.assertEqual(pending_flush["token_ids"], flush_tok)
            self.assertEqual(pending_flush["past_len"], len(pre_cached))
            np.testing.assert_array_equal(
                pending_flush["position_ids"],
                np.full((3, 1, 1), len(pre_cached) + delta1, dtype=np.int64),
            )
            self.assertIsNone(new_image_prefill["token_ids"])
            self.assertEqual(new_image_prefill["past_len"], kv_reused)
            self.assertEqual(new_image_prefill["position_ids"].shape, (3, 1, exp3.seq_len))
            np.testing.assert_array_equal(
                new_image_prefill["position_ids"][:, 0, :], expected_delta_pos
            )
            self.assertEqual(
                new_image_prefill["inputs_embeds"].shape, (1, exp3.seq_len, 8)
            )
            self.assertEqual(session.backend.cached_ids, full_ids)
            self.assertEqual(session.backend.mm_token_type_ids, full_mm)
            self.assertEqual(session.backend.cached_grids, [(1, 4, 4), (1, 4, 8)])
            self.assertEqual(session.backend.rope_delta, expected_new_delta)
            self.assertEqual(session.backend.pending_ids, [_NEXT_TOKEN_ID])
            st = session.stats()
            self.assertEqual(st["images_in_kv"], 2)
            self.assertEqual(st["image_tokens_in_kv"], 12)
            self.assertEqual(st["rope_delta"], expected_new_delta)

            # A text-only turn after the second image keeps the new rope_delta.
            calls.clear()
            r4 = session.send("after second image", stream=False)
            self.assertEqual(r4["rope_delta"], expected_new_delta)
            self.assertEqual(len(calls), 2)
            self.assertEqual(session.backend.cached_grids, [(1, 4, 4), (1, 4, 8)])

    def test_multi_image_first_turn_and_image_max_pixels_cap(self) -> None:
        with self._open(cfg=self._cfg(max_new_tokens=1)) as session:
            calls = self._spy_run_step(session)
            _base_ids, expanded, expected_pos, expected_delta = self._expected_prompt(
                session, "Compare both.", num_images=2
            )
            res = session.send(
                "Compare both.",
                stream=False,
                images=[self.image_path, self.second_image_path],
            )
            self.assertEqual(res["image_count"], 2)
            self.assertEqual(res["image_tokens"], 6)
            self.assertEqual(res["image_grids"], [[1, 4, 4], [1, 2, 4]])
            self.assertEqual(res["rope_delta"], expected_delta)
            self.assertEqual(res["prefill_new_tokens"], expanded.seq_len)
            self.assertEqual(len(calls), 1)
            np.testing.assert_array_equal(
                calls[0]["position_ids"][:, 0, :],
                expected_pos,
            )
            self.assertEqual(
                [img["visual_tokens"] for img in res["images"]], [4, 2]
            )
            self.assertEqual(len(session.backend.cached_image_features), 2)
            self.assertEqual(session.backend.cached_image_features[0].shape, (4, 8))
            self.assertEqual(session.backend.cached_image_features[1].shape, (2, 8))

        # Explicit image_max_pixels cap is forwarded to preprocessing.
        with self._open(cfg=self._cfg(max_new_tokens=1, image_max_pixels=1024)) as session:
            records = session.queue_images([self.image_path])
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].max_pixels_used, 1024)
            self.assertEqual(records[0].grid_thw, (1, 2, 2))
            self.assertEqual(records[0].visual_tokens, 1)
            res = session.send("tiny image", stream=False)
            self.assertEqual(res["image_tokens"], 1)
            self.assertEqual(res["image_grids"], [[1, 2, 2]])
            self.assertEqual(res["images"][0]["max_pixels_used"], 1024)

    def test_rebuild_consistency_reuses_cached_features(self) -> None:
        cfg = self._cfg(max_new_tokens=1)
        with self._open(cfg=cfg) as session:
            events: list[dict] = []
            with contextlib.redirect_stdout(io.StringIO()):
                handle_chat_command(
                    f"/image {self.image_path}",
                    session,
                    stream=False,
                    quiet_metrics=True,
                    events=events,
                )
            encoder = session.backend.runner.vision_encoder
            self.assertIsNotNone(encoder)
            encode_calls = {"n": 0}
            orig_encode = encoder.encode

            def enc_spy(pv, grid):
                encode_calls["n"] += 1
                return orig_encode(pv, grid)

            encoder.encode = enc_spy
            calls = self._spy_run_step(session)
            base_ids, expanded, expected_pos, expected_delta = self._expected_prompt(
                session, "Describe this image.", num_images=1
            )
            res = session.send("Describe this image.", stream=False)
            self.assertEqual(res["image_count"], 1)
            self.assertEqual(encode_calls["n"], 0)  # prepared at /image time
            self.assertEqual(len(calls), 1)
            prefill_embeds = calls[0]["inputs_embeds"]
            prefill_pos = calls[0]["position_ids"]
            np.testing.assert_array_equal(prefill_pos[:, 0, :], expected_pos)
            saved_kv = {k: v.copy() for k, v in session.backend.past_kv.items()}
            saved_ids = list(session.backend.cached_ids)
            saved_mm = list(session.backend.mm_token_type_ids)
            saved_rope = session.backend.rope_delta
            record = session.turns[0].images[0]
            self.assertEqual(saved_ids, expanded.input_ids.tolist())
            self.assertEqual(saved_mm, expanded.mm_token_type_ids.tolist())
            self.assertEqual(saved_rope, expected_delta)

            # Rebuild from full base prompt + cached image record must reproduce exact ids/positions/state.
            calls.clear()
            session.backend.reset()
            session.backend.rebuild_from_ids(base_ids, images=[record])
            self.assertEqual(encode_calls["n"], 0)
            self.assertEqual(len(calls), 1)
            np.testing.assert_array_equal(calls[0]["inputs_embeds"], prefill_embeds)
            np.testing.assert_array_equal(calls[0]["position_ids"], prefill_pos)
            self.assertEqual(session.backend.cached_ids, saved_ids)
            self.assertEqual(session.backend.mm_token_type_ids, saved_mm)
            self.assertEqual(session.backend.pending_ids, [])
            self.assertEqual(session.backend.rope_delta, saved_rope)
            self.assertEqual(session.backend.cached_grids, [(1, 4, 4)])
            for name, arr in saved_kv.items():
                np.testing.assert_array_equal(session.backend.past_kv[name], arr)

            # History rebuild (`_rebuild_kv_from_turns`) also reuses cached features.
            calls.clear()
            session._rebuild_kv_from_turns()
            self.assertEqual(encode_calls["n"], 0)
            self.assertEqual(len(session.backend.cached_grids), 1)
            self.assertEqual(session.backend.rope_delta, expected_delta)
            state_a = {k: v.copy() for k, v in session.backend.past_kv.items()}
            calls.clear()
            session._rebuild_kv_from_turns()
            self.assertEqual(encode_calls["n"], 0)
            for name, arr in state_a.items():
                np.testing.assert_array_equal(session.backend.past_kv[name], arr)

    def test_undo_retry_clear_with_fixed_states_and_images(self) -> None:
        fixed_names = ("past_conv.0", "past_recurrent.0")
        cfg = self._cfg(max_new_tokens=2)
        with self._open(cfg=cfg) as session:
            r1 = session.send("Describe image.", stream=False, images=[self.image_path])
            self.assertEqual(r1["image_count"], 1)
            state1 = {
                "kv": session.kv_token_count,
                "cached": list(session.backend.cached_ids),
                "pending": list(session.backend.pending_ids),
                "mm": list(session.backend.mm_token_type_ids),
                "grids": list(session.backend.cached_grids),
                "rope": session.backend.rope_delta,
                "fixed": {n: session.backend.past_kv[n].copy() for n in fixed_names},
            }
            self.assertEqual(state1["grids"], [(1, 4, 4)])
            self.assertEqual(state1["rope"], r1["rope_delta"])

            encoder = session.backend.runner.vision_encoder
            orig_encode = encoder.encode
            encode_calls = {"n": 0}

            def enc_spy(pv, grid):
                encode_calls["n"] += 1
                return orig_encode(pv, grid)

            encoder.encode = enc_spy

            r2 = session.send("hello again", stream=False)
            self.assertEqual(r2["rope_delta"], r1["rope_delta"])
            state2 = {
                "kv": session.kv_token_count,
                "cached": list(session.backend.cached_ids),
                "pending": list(session.backend.pending_ids),
                "mm": list(session.backend.mm_token_type_ids),
                "grids": list(session.backend.cached_grids),
                "rope": session.backend.rope_delta,
                "fixed": {n: session.backend.past_kv[n].copy() for n in fixed_names},
            }
            self.assertGreater(state2["kv"], state1["kv"])

            events: list[dict] = []
            # /retry first: pops the text turn and regenerates deterministic response/state.
            with contextlib.redirect_stdout(io.StringIO()):
                handle_chat_command(
                    "/retry", session, stream=False, quiet_metrics=True, events=events
                )
            retry_res = events[-1]
            self.assertEqual(retry_res["generated_ids"], r2["generated_ids"])
            self.assertEqual(retry_res["rope_delta"], state2["rope"])
            self.assertEqual(session.kv_token_count, state2["kv"])
            self.assertEqual(session.backend.cached_ids, state2["cached"])
            self.assertEqual(session.backend.pending_ids, state2["pending"])
            self.assertEqual(session.backend.mm_token_type_ids, state2["mm"])
            self.assertEqual(session.backend.cached_grids, state2["grids"])
            self.assertEqual(session.backend.rope_delta, state2["rope"])
            for n in fixed_names:
                np.testing.assert_array_equal(session.backend.past_kv[n], state2["fixed"][n])
            self.assertEqual(encode_calls["n"], 0)

            events = []
            with contextlib.redirect_stdout(io.StringIO()):
                handle_chat_command(
                    "/undo", session, stream=False, quiet_metrics=True, events=events
                )
            self.assertEqual(len(session.turns), 1)
            self.assertEqual(session.kv_token_count, state1["kv"])
            self.assertEqual(session.backend.cached_ids, state1["cached"])
            self.assertEqual(session.backend.pending_ids, state1["pending"])
            self.assertEqual(session.backend.mm_token_type_ids, state1["mm"])
            self.assertEqual(session.backend.cached_grids, state1["grids"])
            self.assertEqual(session.backend.rope_delta, state1["rope"])
            for n in fixed_names:
                np.testing.assert_array_equal(session.backend.past_kv[n], state1["fixed"][n])

            # /retry on an image turn reuses cached vision features and preserves images.
            with contextlib.redirect_stdout(io.StringIO()):
                handle_chat_command(
                    "/clear", session, stream=False, quiet_metrics=True, events=[]
                )
            self.assertEqual(session.kv_token_count, 0)
            self.assertEqual(session.backend.rope_delta, 0)
            self.assertEqual(session.backend.cached_grids, [])
            self.assertEqual(session.backend.mm_token_type_ids, [])
            r_img = session.send("Describe image.", stream=False, images=[self.image_path])
            img_kv = session.kv_token_count
            events = []
            with contextlib.redirect_stdout(io.StringIO()):
                handle_chat_command(
                    "/retry", session, stream=False, quiet_metrics=True, events=events
                )
            img_retry = events[-1]
            self.assertEqual(img_retry["image_count"], 1)
            self.assertEqual(img_retry["images"][0]["path"], str(self.image_path))
            self.assertEqual(img_retry["generated_ids"], r_img["generated_ids"])
            self.assertEqual(img_retry["rope_delta"], r_img["rope_delta"])
            self.assertEqual(session.kv_token_count, img_kv)
            self.assertEqual(session.backend.cached_grids, [(1, 4, 4)])
            self.assertEqual(encode_calls["n"], 0)
            self.assertEqual(len(session.turns), 1)
            self.assertEqual(session.turns[0].image_count, 1)

            # Undo the only image turn -> rollback to initial empty state.
            popped = session.undo()
            self.assertIsNotNone(popped)
            self.assertEqual(popped.image_count, 1)
            self.assertEqual(len(session.turns), 0)
            self.assertEqual(session.kv_token_count, 0)
            self.assertEqual(session.backend.rope_delta, 0)
            self.assertEqual(session.backend.cached_grids, [])
            self.assertEqual(session.backend.mm_token_type_ids, [])
            for n in fixed_names:
                self.assertFalse(np.any(session.backend.past_kv[n]))

    def test_context_eviction_whole_turns_never_splits_image(self) -> None:
        # Scenario 1: oldest text turn evicted; image turn + later text turns kept.
        cfg = self._cfg(max_new_tokens=1, max_context_len=200)
        with self._open(cfg=cfg) as session:
            r1 = session.send("a" * 60, stream=False)
            self.assertEqual(r1["evicted_turns"], 0)
            r2 = session.send("Describe image.", stream=False, images=[self.image_path])
            self.assertEqual(r2["image_count"], 1)
            r3 = session.send("another", stream=False)
            self.assertEqual(r3["evicted_turns"], 0)
            r4 = session.send("turn four", stream=False)
            self.assertEqual(r4["evicted_turns"], 1)
            self.assertEqual([len(t.images) for t in session.turns], [1, 0, 0])
            self.assertEqual([t.user for t in session.turns], ["Describe image.", "another", "turn four"])
            self.assertEqual(session.backend.cached_grids, [(1, 4, 4)])
            self.assertEqual(len(session.backend.mm_token_type_ids), len(session.backend.cached_ids))
            self.assertEqual(sum(1 for t in session.backend.mm_token_type_ids if t == 1), 4)
            self.assertEqual(session.backend.rope_delta, r2["rope_delta"])
            self.assertEqual(r4["rope_delta"], r2["rope_delta"])
            self.assertLessEqual(r4["kv_total_tokens"], 200)
            st = session.stats()
            self.assertEqual(st["image_turn_count"], 1)
            self.assertEqual(st["total_images"], 1)
            self.assertEqual(st["total_image_tokens"], 4)
            self.assertEqual(st["images_in_kv"], 1)
            self.assertEqual(st["image_tokens_in_kv"], 4)
            self.assertEqual(st["rope_delta"], r2["rope_delta"])
            self.assertEqual(st["evicted_turns_total"], 1)
            next_r = session.send("after eviction", stream=False)
            self.assertEqual(next_r["rope_delta"], r2["rope_delta"])
            self.assertGreaterEqual(len(session.turns), 2)

        # Scenario 2: image turn is oldest -> evicted as a whole; no stale placeholders/grids.
        cfg2 = self._cfg(max_new_tokens=1, max_context_len=130)
        with self._open(cfg=cfg2) as session:
            r1 = session.send("Describe image.", stream=False, images=[self.image_path])
            self.assertEqual(r1["image_count"], 1)
            session.send("hello again", stream=False)
            r3 = session.send("another text turn", stream=False)
            self.assertGreaterEqual(r3["evicted_turns"], 1)
            self.assertEqual([len(t.images) for t in session.turns], [0, 0])
            self.assertEqual(session.backend.cached_grids, [])
            self.assertEqual(session.backend.rope_delta, 0)
            self.assertFalse(any(t == 1 for t in session.backend.mm_token_type_ids))
            self.assertEqual(sum(1 for t in session.turns if t.images), 0)
            self.assertLessEqual(r3["kv_total_tokens"], 130)
            st = session.stats()
            self.assertEqual(st["images_in_kv"], 0)
            self.assertEqual(st["rope_delta"], 0)
            self.assertEqual(st["total_images"], 0)

    def test_image_turn_too_large_for_budget_raises_without_splitting(self) -> None:
        cfg = self._cfg(max_new_tokens=1, max_context_len=30)
        with self._open(cfg=cfg) as session:
            queued = session.queue_images([self.image_path])
            self.assertEqual(len(queued), 1)
            with self.assertRaises(RuntimeError) as ctx:
                session.send("hi", stream=False)
            msg = str(ctx.exception)
            self.assertIn("Image turn", msg)
            self.assertTrue("without splitting" in msg or "budget" in msg)
            # Atomic pending queue + no KV/history corruption.
            self.assertEqual(len(session.pending_images), 1)
            self.assertEqual(session.kv_token_count, 0)
            self.assertEqual(len(session.turns), 0)
            self.assertEqual(session.backend.cached_grids, [])
            session.clear()
            self.assertEqual(len(session.pending_images), 0)

    def test_nonvision_bundle_and_gemma_template_reject_images(self) -> None:
        nonvision = self.work / "bundle_nonvision"
        if nonvision.exists():
            shutil.rmtree(nonvision)
        shutil.copytree(self.bundle, nonvision)
        manifest_path = nonvision / "llm_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("vision_encoder_model", "processor_config", "preprocessor_config"):
            manifest.pop(key, None)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        vision_file = nonvision / "vision_encoder_tiny.onnx"
        if vision_file.exists():
            vision_file.unlink()

        with self._open(bundle=nonvision) as session:
            cap = session.image_capability()
            self.assertFalse(cap["supported"])
            self.assertIn("vision_encoder_model", cap["reason"])
            events: list[dict] = []
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                handle_chat_command(
                    f"/image {self.image_path}",
                    session,
                    stream=False,
                    quiet_metrics=True,
                    events=events,
                )
            self.assertIn("unsupported", out.getvalue())
            self.assertEqual(len(session.pending_images), 0)
            self.assertFalse(events[-1]["supported"])
            st = session.stats()
            self.assertFalse(st["supports_images"])
            self.assertEqual(st["pending_image_count"], 0)
            text_res = session.send("hi", stream=False)
            self.assertEqual(text_res["response"], "cc")
            self.assertNotIn("image_count", text_res)
            kv_before = session.kv_token_count
            with self.assertRaises(ValueError) as ctx:
                session.send("look", stream=False, images=[self.image_path])
            self.assertIn("unsupported", str(ctx.exception))
            self.assertEqual(session.kv_token_count, kv_before)

        # Vision-capable manifest but non-chatml (Gemma-style) template -> unsupported.
        gemma_bundle = self.work / "bundle_gemma_template"
        if gemma_bundle.exists():
            shutil.rmtree(gemma_bundle)
        shutil.copytree(self.bundle, gemma_bundle)
        tc_path = gemma_bundle / "tokenizer_config.json"
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        tc["chat_template"] = _GEMMA_TEMPLATE
        tc_path.write_text(json.dumps(tc, indent=2), encoding="utf-8")
        self.assertEqual(detect_chat_template(gemma_bundle).family, "gemma")
        with self._open(bundle=gemma_bundle) as session:
            cap = session.image_capability()
            self.assertFalse(cap["supported"])
            self.assertIn("chatml", cap["reason"])
            events = []
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                handle_chat_command(
                    f"/image {self.image_path}",
                    session,
                    stream=False,
                    quiet_metrics=True,
                    events=events,
                )
            self.assertIn("unsupported", out.getvalue())
            self.assertEqual(len(session.pending_images), 0)
            with self.assertRaises(ValueError):
                session.send("hi", stream=False, images=[self.image_path])


if __name__ == "__main__":
    unittest.main()
