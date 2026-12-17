"""Launch script for the LabelDose Interactive Showcase FastAPI application."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import uvicorn

from labeldose.api.server import DEFAULT_ADAPTER_DIR, create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LabelDose interactive showcase web app.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default=None,
        help=f"Optional path to LoRA adapter directory (default: {DEFAULT_ADAPTER_DIR}).",
    )
    parser.add_argument(
        "--replay-only",
        action="store_true",
        help="Disable live model loading and serve strictly from saved_replay / rule_baseline.",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Preload available live base/adapted models at startup instead of lazy loading.",
    )
    args = parser.parse_args()

    adapter_path = Path(args.adapter_dir) if args.adapter_dir else DEFAULT_ADAPTER_DIR
    enable_live = not args.replay_only

    app_instance = create_app(
        adapter_dir=adapter_path,
        enable_live=enable_live,
        preload_live=args.preload,
    )
    health = app_instance.state.runtime.get_health_payload()
    print(
        f"[LabelDose] Starting showcase at http://{args.host}:{args.port} | "
        f"checkpoint={health['checkpoint_version']} | "
        f"live_adapted={health['live_adapted_available']} | "
        f"replay_rows={health['replay_row_count']}",
        flush=True,
    )
    uvicorn.run(app_instance, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
