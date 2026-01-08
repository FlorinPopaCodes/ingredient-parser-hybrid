#!/usr/bin/env python3
# /// script
# dependencies = ["requests", "rich"]
# ///
"""Verify CRF output with LLM fallback for low-confidence results.

Pipeline step 2: Takes output from crf_to_jsonl.py and uses LLM to
verify/modify low-confidence results.

Usage:
    uv run verify_crf.py parsed_crf.jsonl -o verified.jsonl
    uv run verify_crf.py parsed_crf.jsonl -t 0.90 --dry-run
"""

import argparse
import json
import sys
import time
from pathlib import Path

import requests
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
)

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "llama3.2:3b"
MAX_RETRIES = 3
DEFAULT_THRESHOLD = 0.80

PROMPT_TEMPLATE = """Extract the main food ingredient name(s) from this recipe line.

RULES:
- Return the base ingredient name, not quantities, units, or preparation methods
- For compound items like "beef tenderloin" or "chicken wings", keep them together
- For alternatives like "butter or margarine", list both
- For flavored products like "chive and onion goat cheese", return just the base product: "goat cheese"
- Ignore brand names, just return the ingredient
- If NOT a food ingredient (equipment, container), return is_food: false

EXAMPLES:
Input: "1 pound finely ground beef tenderloin"
Output: {{"ingredients": ["beef tenderloin"], "is_food": true}}

Input: "3 pounds chicken wing pieces, drumettes and flats"
Output: {{"ingredients": ["chicken wings"], "is_food": true}}

Input: "2 tablespoons butter or margarine"
Output: {{"ingredients": ["butter", "margarine"], "is_food": true}}

Input: "1 (4 ounce) package chive and onion-flavored goat cheese"
Output: {{"ingredients": ["goat cheese"], "is_food": true}}

Input: "12 frozen cooked meatballs (such as Johnsonville®), thawed"
Output: {{"ingredients": ["meatballs"], "is_food": true}}

Input: "salt and ground white pepper to taste"
Output: {{"ingredients": ["salt", "white pepper"], "is_food": true}}

Input: "9x13 inch baking dish"
Output: {{"ingredients": [], "is_food": false}}

Input: "1 (14 pound) thawed whole turkey, neck and giblets removed"
Output: {{"ingredients": ["turkey"], "is_food": true}}

Input: "5 ribs and leaves of bok choy, chopped"
Output: {{"ingredients": ["bok choy"], "is_food": true}}

Input: "2 cups crushed buttery round crackers"
Output: {{"ingredients": ["crackers"], "is_food": true}}

Input: "0.25 cup toenjang (fermented soybean paste)"
Output: {{"ingredients": ["toenjang"], "is_food": true}}

Input: "1 cup blanched slivered almonds"
Output: {{"ingredients": ["almonds"], "is_food": true}}

Now extract from this line:
Input: "{ingredient}"
Output:"""


def validate_llm_response(result: dict) -> bool:
    """Check if LLM response matches expected format."""
    if "ingredients" not in result or "is_food" not in result:
        return False
    if not isinstance(result["ingredients"], list):
        return False
    if not isinstance(result["is_food"], bool):
        return False
    # All ingredients must be strings
    if not all(isinstance(ing, str) for ing in result["ingredients"]):
        return False
    return True


def verify_with_llm(source: str) -> tuple[list[str], bool]:
    """Verify ingredient with LLM, return (ingredients, success)."""
    prompt = PROMPT_TEMPLATE.format(ingredient=source)

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": LLM_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0, "num_predict": 100},
                    "format": "json",
                },
                timeout=30,
            )
            text = response.json().get("response", "").strip()
            result = json.loads(text)

            # Strict format validation - retry if invalid
            if not validate_llm_response(result):
                continue

            if result["is_food"] and result["ingredients"]:
                return result["ingredients"], True
            elif not result["is_food"]:
                return [], True  # Valid response: not a food ingredient

        except (json.JSONDecodeError, requests.RequestException, KeyError):
            continue

    return [], False


def main():
    parser = argparse.ArgumentParser(
        description="Verify CRF output with LLM fallback"
    )
    parser.add_argument("input", type=Path, help="Input JSONL from crf_to_jsonl.py")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("verified.jsonl"),
        help="Output JSONL file",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Confidence threshold for LLM verification (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be sent to LLM without calling",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: {args.input} not found", file=sys.stderr)
        sys.exit(1)

    # Count lines for progress bar
    with open(args.input) as f:
        total = sum(1 for _ in f)

    print(f"Processing {total} ingredients (threshold: {args.threshold})...")
    if args.dry_run:
        print("[DRY RUN] No LLM calls will be made")

    # Stats tracking
    stats = {"passed": 0, "verified": 0, "llm_failed": 0}
    low_confidence_samples = []
    start_time = time.time()

    with open(args.output, "w") as out_file:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
        ) as progress:
            task = progress.add_task("Verifying...", total=total)

            with open(args.input) as in_file:
                for line in in_file:
                    record = json.loads(line)
                    source = record["source"]
                    confidence = record["confidence"]

                    # High confidence - pass through
                    if confidence >= args.threshold:
                        stats["passed"] += 1
                        out_file.write(json.dumps(record) + "\n")
                        out_file.flush()
                        progress.advance(task)
                        continue

                    # Low confidence - LLM verification
                    if args.dry_run:
                        if len(low_confidence_samples) < 20:
                            low_confidence_samples.append((source, confidence))
                        stats["verified"] += 1  # Would be verified
                        out_file.write(json.dumps(record) + "\n")
                    else:
                        verified_ingredients, success = verify_with_llm(source)
                        if success:
                            record["verified"] = True
                            # Only add modified_ingredients if different from original
                            if verified_ingredients != record["ingredients"]:
                                record["modified_ingredients"] = verified_ingredients
                            stats["verified"] += 1
                        else:
                            record["llm_failed"] = True
                            stats["llm_failed"] += 1
                        out_file.write(json.dumps(record) + "\n")

                    out_file.flush()
                    progress.advance(task)

    elapsed = time.time() - start_time

    # Summary
    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"Results written to: {args.output}")
    print(f"Stats: {stats}")
    print(
        f"  Passed (high confidence): {stats['passed']} ({100*stats['passed']/total:.1f}%)"
    )
    print(f"  Verified (LLM):           {stats['verified']} ({100*stats['verified']/total:.1f}%)")
    if stats["llm_failed"]:
        print(f"  LLM failed:               {stats['llm_failed']}")

    if args.dry_run and low_confidence_samples:
        print(f"\n[Dry run] Would send {stats['verified']} items to LLM:")
        for source, conf in low_confidence_samples[:10]:
            print(f"  {conf:.3f}: {source!r}")


if __name__ == "__main__":
    main()
