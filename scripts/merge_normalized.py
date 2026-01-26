#!/usr/bin/env python3
# /// script
# dependencies = ["rich"]
# ///
"""
Merge normalized ingredient data into recipe files.

Takes normalized_xxx.jsonl (per-ingredient parsing results) and merges with
data/recipes_xxx.jsonl to create enriched recipe files with parsed_ingredients.

For each ingredient string in a recipe, looks up the parsing result and adds
a parsed_ingredients dict mapping source strings to parsed ingredient arrays
(merged from 'ingredients' and 'normalized' fields, deduplicated).

Also drops 'ingredient_groups' from recipes.

Usage:
    uv run scripts/merge_normalized.py normalized_100.jsonl data/recipes_100.jsonl -o data/recipes_100_enriched.jsonl
"""

import argparse
import json
from pathlib import Path

from rich.console import Console


def load_normalized_lookup(normalized_path: Path) -> dict[str, list[str]]:
    """Load normalized data into a lookup table: source -> deduplicated ingredients.

    Merges 'ingredients' and 'normalized' arrays, drops 'confidence'.
    """
    lookup = {}
    with open(normalized_path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            source = record["source"]

            # Collect all ingredients from both fields
            ingredients = record.get("ingredients", [])
            normalized = record.get("normalized", [])

            # Merge and deduplicate while preserving order
            seen = set()
            merged = []
            for item in ingredients + normalized:
                if item not in seen:
                    seen.add(item)
                    merged.append(item)

            lookup[source] = merged

    return lookup


def enrich_recipes(
    recipes_path: Path,
    lookup: dict[str, list[str]],
    console: Console,
) -> tuple[list[dict], int, int]:
    """Enrich recipes with parsed_ingredients for each ingredient string.

    Returns: (enriched_recipes, num_matched, num_missed)
    """
    enriched = []
    total_matched = 0
    total_missed = 0

    with open(recipes_path, encoding="utf-8") as f:
        for line in f:
            recipe = json.loads(line)
            ingredients = recipe.get("ingredients", [])

            # Drop ingredient_groups
            recipe.pop("ingredient_groups", None)

            # Build parsed_ingredients as dict: source -> [parsed]
            parsed_ingredients = {}
            for ing_str in ingredients:
                if ing_str in lookup:
                    parsed_ingredients[ing_str] = lookup[ing_str]
                    total_matched += 1
                else:
                    parsed_ingredients[ing_str] = []
                    total_missed += 1

            recipe["parsed_ingredients"] = parsed_ingredients
            enriched.append(recipe)

    return enriched, total_matched, total_missed


def main():
    parser = argparse.ArgumentParser(
        description="Merge normalized ingredient data into recipe files"
    )
    parser.add_argument(
        "normalized", type=Path,
        help="Input normalized JSONL file (e.g., normalized_100.jsonl)"
    )
    parser.add_argument(
        "recipes", type=Path,
        help="Input recipes JSONL file (e.g., data/recipes_100.jsonl)"
    )
    parser.add_argument(
        "--output", "-o", type=Path, required=True,
        help="Output enriched recipes JSONL file"
    )
    args = parser.parse_args()

    console = Console()

    # Load normalized data
    console.print(f"[bold]Loading normalized data from {args.normalized}...[/bold]")
    lookup = load_normalized_lookup(args.normalized)
    console.print(f"  Loaded {len(lookup)} ingredient mappings")

    # Enrich recipes
    console.print(f"\n[bold]Enriching recipes from {args.recipes}...[/bold]")
    enriched, matched, missed = enrich_recipes(args.recipes, lookup, console)
    console.print(f"  Processed {len(enriched)} recipes")
    console.print(f"  Matched: {matched}, Missed: {missed}")

    # Write output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for recipe in enriched:
            f.write(json.dumps(recipe) + "\n")

    console.print(f"\n[green]Wrote {len(enriched)} enriched recipes to {args.output}[/green]")


if __name__ == "__main__":
    main()
