from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .api import capabilities, profiles, resolve_profile, run_benchmark
from .benchmark import RequestError


def _read_request(path: str) -> object:
    if path == "-":
        return json.load(sys.stdin)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(payload: object, path: Path | None) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path is None:
        sys.stdout.write(rendered)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="clc-sim",
        description="CLC simulator experimental v0 JSON contract",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("capabilities")
    profile_parser = sub.add_parser("profiles")
    profile_parser.add_argument("profile_id", nargs="?")
    sub.add_parser("version")
    run_parser = sub.add_parser("benchmark-run")
    run_parser.add_argument("--request", required=True, help="JSON path or '-' for stdin")
    run_parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "capabilities":
            _write(capabilities(), None)
        elif args.command == "profiles":
            payload = resolve_profile(args.profile_id) if args.profile_id else profiles()
            _write(payload, None)
        elif args.command == "version":
            _write(
                {
                    "package": "clc-sim",
                    "version": __version__,
                    "contract_status": "experimental_v0",
                },
                None,
            )
        elif args.command == "benchmark-run":
            _write(run_benchmark(_read_request(args.request)), args.output)
    except (OSError, json.JSONDecodeError, RequestError, ValueError) as error:
        sys.stderr.write(
            json.dumps(
                {
                    "schema_version": "clc-sim.error/v0",
                    "error": type(error).__name__,
                    "message": str(error),
                },
                sort_keys=True,
            )
            + "\n"
        )
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
