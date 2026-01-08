#!/usr/bin/env python3
# /// script
# dependencies = ["ingredient-parser-nlp", "rich"]
# ///
"""Parse ingredients with CRF and stream JSONL output.

Usage:
    uv run crf_to_jsonl.py data/recipes_100.jsonl -o parsed_crf.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

from ingredient_parser import parse_ingredient
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
)


def parse_with_crf(raw: str) -> tuple[list[str], float]:
    """Parse ingredient string with CRF, return (names, confidence)."""
    try:
        result = parse_ingredient(raw)
        if result.name and len(result.name) > 0:
            names = [n.text for n in result.name]
            confidence = min(n.confidence for n in result.name)
            return names, confidence
        return [], 0.0
    except Exception:
        return [], 0.0


def count_ingredients(input_path: Path) -> int:
    """Count total ingredients in JSONL file."""
    count = 0
    with open(input_path) as f:
        for line in f:
            recipe = json.loads(line)
            count += len(recipe.get("ingredients", []))
    return count


def main():
    parser = argparse.ArgumentParser(
        description="Parse ingredients with CRF and output JSONL"
    )
    parser.add_argument("input", type=Path, help="Input JSONL file with recipes")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("parsed_crf.jsonl"),
        help="Output JSONL file",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: {args.input} not found", file=sys.stderr)
        sys.exit(1)

    total = count_ingredients(args.input)
    print(f"Processing {total} ingredients...")

    seen = set()
    written = 0

    with open(args.output, "w") as out_file:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
        ) as progress:
            task = progress.add_task("Parsing...", total=total)

            with open(args.input) as in_file:
                for line in in_file:
                    recipe = json.loads(line)
                    for raw in recipe.get("ingredients", []):
                        progress.advance(task)
                        if raw in seen:
                            continue
                        seen.add(raw)
                        names, confidence = parse_with_crf(raw)
                        out_file.write(
                            json.dumps(
                                {
                                    "source": raw,
                                    "ingredients": names,
                                    "confidence": round(confidence, 4),
                                }
                            )
                            + "\n"
                        )
                        out_file.flush()
                        written += 1

    print(f"Wrote {written:,} unique sources ({total:,} total, {total/written:.1f}x dedup)")


if __name__ == "__main__":
    main()
