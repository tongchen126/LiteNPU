#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Package CLI dispatcher for `python3 -m litenpu.software.llm`.

Subcommands:
  * `chat [args...]`   — unified single-turn runner & multi-turn chat CLI (default; `run` alias also supported)
  * `serve [args...]`  — OpenAI-compatible HTTP/SSE server (lazily imported ONLY on `serve`)
  * `export [args...]` — unified SafeTensors / pre-exported ONNX LLM exporter (lazily imported ONLY on `export`)

When no subcommand is given or the first argument starts with `-`, defaults to `chat`.
"""

from __future__ import annotations

import inspect
import sys


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)

    if raw_args and raw_args[0] == "export":
        rest = raw_args[1:]
        from litenpu.software.llm.export_llm import main as export_main

        return int(export_main(rest))

    if raw_args and raw_args[0] == "serve":
        rest = raw_args[1:]
        from litenpu.software.llm.serve_llm import main as serve_main

        if len(inspect.signature(serve_main).parameters) >= 1:
            return int(serve_main(rest))  # type: ignore[call-arg]
        prev_argv = sys.argv[:]
        try:
            sys.argv = [f"{prev_argv[0]} serve" if prev_argv else "serve", *rest]
            return int(serve_main())
        finally:
            sys.argv = prev_argv

    if raw_args and raw_args[0] in ("chat", "run"):
        rest = raw_args[1:]
    else:
        rest = raw_args

    from litenpu.software.llm.chat_llm import main as chat_main

    return int(chat_main(rest))


if __name__ == "__main__":
    raise SystemExit(main())
