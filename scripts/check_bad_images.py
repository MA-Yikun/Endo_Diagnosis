#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check image files referenced by dataset JSON files.")
    parser.add_argument(
        "--json",
        type=str,
        nargs="+",
        default=[],
        help="One or more dataset json files to scan.",
    )
    parser.add_argument(
        "--json-dir",
        type=str,
        default="",
        help="Scan all json files under this directory.",
    )
    parser.add_argument(
        "--save",
        type=str,
        default="",
        help="Optional path to save bad image records.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def is_dataset_json(data: dict) -> bool:
    if not isinstance(data, dict) or not data:
        return False
    for value in data.values():
        if not isinstance(value, list):
            return False
    return True


def iter_image_records(json_path: Path):
    data = load_json(json_path)
    if not is_dataset_json(data):
        raise ValueError(f"Skip non-dataset json: {json_path}")
    for class_name, paths in data.items():
        for image_path in paths:
            yield class_name, Path(image_path)


def check_image(path: Path) -> str | None:
    if not path.exists():
        return "missing_file"
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.convert("RGB")
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"


def main() -> None:
    args = parse_args()
    bad_records: list[str] = []
    checked = 0
    json_paths: list[Path] = []

    if args.json_dir:
        json_paths.extend(sorted(Path(args.json_dir).glob("*.json")))
    json_paths.extend(Path(json_file) for json_file in args.json)

    # Keep order stable while removing duplicates.
    unique_json_paths: list[Path] = []
    seen = set()
    for path in json_paths:
        path = path.resolve()
        if path in seen:
            continue
        seen.add(path)
        unique_json_paths.append(path)

    if not unique_json_paths:
        raise ValueError("Please provide --json and/or --json-dir.")

    for json_path in unique_json_paths:
        print(f"[Scan] {json_path}")
        try:
            for class_name, image_path in iter_image_records(json_path):
                checked += 1
                error = check_image(image_path)
                if error is None:
                    continue
                record = f"{json_path}\t{class_name}\t{image_path}\t{error}"
                bad_records.append(record)
                print(record)
        except ValueError as exc:
            print(f"[Skip] {exc}")

    print(f"[Done] checked={checked}, bad={len(bad_records)}")

    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text("\n".join(bad_records) + ("\n" if bad_records else ""), encoding="utf-8")
        print(f"[Saved] {save_path}")


if __name__ == "__main__":
    main()
