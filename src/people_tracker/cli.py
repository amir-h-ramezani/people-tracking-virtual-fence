from __future__ import annotations

import argparse
from pathlib import Path
import sys

from people_tracker.config import load_config
from people_tracker.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Track people, monitor a virtual fence, and export occupancy logs."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Authorized input video.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Output directory (default: outputs).",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Show an OpenCV preview window. Press q to stop.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device (default: auto).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(
        sys.argv[1:] if argv is None else argv
    )

    try:
        config = load_config(args.config)
        run_pipeline(
            input_video=args.input.expanduser().resolve(),
            output_directory=args.output_dir.expanduser().resolve(),
            config=config,
            display=args.display,
            device_name=args.device,
        )
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
