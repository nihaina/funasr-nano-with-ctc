#!/usr/bin/env python3
"""Write SHA-256 hashes for every shipped model and tokenizer asset."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("SHA256SUMS.txt"))
    args = parser.parse_args()
    root = args.root.resolve()
    files = sorted(
        path
        for folder in (root / "models", root / "assets")
        if folder.exists()
        for path in folder.rglob("*")
        if path.is_file()
    )
    lines = []
    for index, path in enumerate(files, start=1):
        relative = path.relative_to(root).as_posix()
        lines.append(f"{digest(path)}  {relative}")
        print(f"{index}/{len(files)} {relative}", flush=True)
    output = args.output if args.output.is_absolute() else root / args.output
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output} ({len(files)} files)")


if __name__ == "__main__":
    main()
