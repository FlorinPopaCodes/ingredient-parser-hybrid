#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "rich", "sentence-transformers", "scikit-learn"]
# ///
"""
Pipeline step 3: Normalize ingredients via embedding-based clustering.

Takes verified JSONL from verify_crf.py and normalizes ingredient names
by clustering similar names and selecting canonical representatives.

Usage:
    uv run scripts/cluster_ingredients.py verified.jsonl -o normalized.jsonl -t 0.30
    uv run scripts/cluster_ingredients.py verified.jsonl --compare  # threshold comparison
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
from rich.console import Console
from rich.progress import Progress
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering


QUALIFIERS = [
    "fresh", "dried", "ground", "chopped", "minced", "sliced", "diced",
    "crushed", "grated", "shredded", "frozen", "canned", "cooked", "raw",
    "whole", "halved", "quartered", "cubed", "peeled", "seeded", "pitted",
    "trimmed", "rinsed", "drained", "packed", "sifted", "melted", "softened",
    "chilled", "room temperature", "hot", "cold", "warm", "boiling",
]

THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]


class ClusterResult(NamedTuple):
    threshold: float
    num_clusters: int
    avg_size: float
    max_size: int
    single_item_count: int
    clusters: dict[str, list[str]]  # canonical -> members


def load_ingredients(jsonl_path: str) -> tuple[list[str], Counter, list[dict]]:
    """Load ingredients from JSONL and return unique names with frequencies.

    Extracts from modified_ingredients if present, otherwise from ingredients.
    Returns: (unique_ingredients, frequency_counter, original_records)
    """
    frequency = Counter()
    records = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            records.append(record)
            # Use modified_ingredients if LLM verified, otherwise original
            ingredients = record.get("modified_ingredients", record.get("ingredients", []))
            for ing in ingredients:
                if ing:
                    frequency[ing] += 1
    return list(frequency.keys()), frequency, records


def score_canonical(name: str, cluster_members: list[str], frequency: Counter) -> float:
    """Score an ingredient name for canonical selection.

    Higher score = better canonical candidate.
    Factors:
    - Shorter names preferred (+10 per char saved)
    - More frequent in dataset (+5 per occurrence)
    - No qualifiers (fresh/dried/etc) preferred (+20)
    """
    score = 100.0

    # Shorter is better
    max_len = max(len(m) for m in cluster_members)
    score += (max_len - len(name)) * 10

    # More frequent is better
    score += frequency.get(name, 0) * 5

    # No qualifiers is better
    name_lower = name.lower()
    if not any(q in name_lower for q in QUALIFIERS):
        score += 20

    return score


def select_canonical(cluster_members: list[str], frequency: Counter) -> str:
    """Select the best canonical name for a cluster."""
    if len(cluster_members) == 1:
        return cluster_members[0]

    scored = [(score_canonical(m, cluster_members, frequency), m) for m in cluster_members]
    scored.sort(reverse=True)
    return scored[0][1]


def cluster_at_threshold(
    embeddings: np.ndarray,
    ingredients: list[str],
    frequency: Counter,
    threshold: float,
) -> ClusterResult:
    """Run clustering at a specific threshold and return results."""
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=threshold,
        metric="cosine",
        linkage="average",
    )
    labels = clustering.fit_predict(embeddings)

    # Group by label
    groups = defaultdict(list)
    for ing, label in zip(ingredients, labels):
        groups[label].append(ing)

    # Select canonical names
    clusters = {}
    for label, members in groups.items():
        canonical = select_canonical(members, frequency)
        clusters[canonical] = sorted(members, key=lambda x: -frequency.get(x, 0))

    # Stats
    sizes = [len(m) for m in clusters.values()]
    single_item = sum(1 for s in sizes if s == 1)

    return ClusterResult(
        threshold=threshold,
        num_clusters=len(clusters),
        avg_size=np.mean(sizes) if sizes else 0,
        max_size=max(sizes) if sizes else 0,
        single_item_count=single_item,
        clusters=clusters,
    )


def find_interesting_example(result: ClusterResult) -> tuple[str, list[str]]:
    """Find an interesting multi-member cluster for display."""
    # Prefer clusters with 3-8 members
    candidates = [(k, v) for k, v in result.clusters.items() if 3 <= len(v) <= 8]
    if candidates:
        # Return the one with most members in preferred range
        candidates.sort(key=lambda x: len(x[1]), reverse=True)
        return candidates[0]

    # Fallback: largest cluster
    largest = max(result.clusters.items(), key=lambda x: len(x[1]))
    return largest


def print_comparison_table(results: list[ClusterResult], console: Console) -> None:
    """Print markdown comparison table."""
    console.print("\n## Clustering Results\n")
    console.print("| Threshold | Clusters | Avg Size | Max Size | Single-item | Example: canonical -> [variants] |")
    console.print("|-----------|----------|----------|----------|-------------|----------------------------------|")

    for r in results:
        canonical, members = find_interesting_example(r)
        # Truncate example for display
        if len(members) > 4:
            example_members = members[:3] + [f"...+{len(members)-3} more"]
        else:
            example_members = members
        example = f"{canonical} -> {example_members}"
        if len(example) > 60:
            example = example[:57] + "..."

        console.print(
            f"| {r.threshold:.2f}      | {r.num_clusters:>8} | {r.avg_size:>8.1f} | "
            f"{r.max_size:>8} | {r.single_item_count:>11} | {example} |"
        )


def print_detailed_clusters(result: ClusterResult, console: Console, min_size: int = 3) -> None:
    """Print detailed view of clusters above a minimum size."""
    console.print(f"\n### Threshold {result.threshold:.2f} Details\n")
    console.print(f"#### Large Clusters (size >= {min_size})\n")

    large_clusters = [(k, v) for k, v in result.clusters.items() if len(v) >= min_size]
    large_clusters.sort(key=lambda x: len(x[1]), reverse=True)

    for canonical, members in large_clusters[:15]:  # Top 15
        other_members = [m for m in members if m != canonical]
        if other_members:
            display_members = other_members[:5]
            if len(other_members) > 5:
                display_members.append(f"...+{len(other_members)-5} more")
            console.print(f"- **{canonical}** ({len(members)}): {', '.join(display_members)}")
        else:
            console.print(f"- **{canonical}** (1)")


def build_ingredient_mapping(clusters: dict[str, list[str]]) -> dict[str, str]:
    """Build ingredient -> canonical mapping from clusters."""
    mapping = {}
    for canonical, members in clusters.items():
        for member in members:
            mapping[member] = canonical
    return mapping


def normalize_records(
    records: list[dict], mapping: dict[str, str]
) -> tuple[list[dict], int]:
    """Apply normalization mapping to records.

    Returns: (normalized_records, num_changed)
    """
    num_changed = 0
    normalized = []

    for record in records:
        new_record = record.copy()
        # Get current ingredients (modified or original)
        current = record.get("modified_ingredients", record.get("ingredients", []))

        # Normalize each ingredient
        normalized_ings = [mapping.get(ing, ing) for ing in current]

        # Only add normalized field if different
        if normalized_ings != current:
            new_record["normalized"] = normalized_ings
            num_changed += 1

        normalized.append(new_record)

    return normalized, num_changed


def main():
    parser = argparse.ArgumentParser(
        description="Normalize ingredients via embedding-based clustering"
    )
    parser.add_argument("input", type=Path, help="Verified JSONL from verify_crf.py")
    parser.add_argument(
        "--threshold", "-t", type=float, default=0.30,
        help="Distance threshold for clustering (default: 0.30)"
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("normalized.jsonl"),
        help="Output JSONL file (default: normalized.jsonl)"
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Compare multiple thresholds instead of normalizing"
    )
    parser.add_argument(
        "--mapping", type=Path,
        help="Also save cluster mapping to this JSON file"
    )
    parser.add_argument(
        "--model", default="all-MiniLM-L6-v2",
        help="SentenceTransformer model name"
    )
    args = parser.parse_args()

    console = Console()

    # Load data
    console.print(f"[bold]Loading ingredients from {args.input}...[/bold]")
    ingredients, frequency, records = load_ingredients(args.input)
    console.print(f"Found {len(ingredients)} unique ingredients ({len(records)} records)")

    # Embed
    console.print(f"\n[bold]Embedding with {args.model}...[/bold]")
    model = SentenceTransformer(args.model)
    with Progress() as progress:
        task = progress.add_task("Encoding...", total=len(ingredients))
        embeddings = model.encode(ingredients, show_progress_bar=False)
        progress.update(task, completed=len(ingredients))

    if args.compare:
        # Comparison mode
        console.print(f"\n[bold]Comparing thresholds: {THRESHOLDS}[/bold]")
        results = []

        with Progress() as progress:
            task = progress.add_task("Clustering...", total=len(THRESHOLDS))
            for t in THRESHOLDS:
                result = cluster_at_threshold(embeddings, ingredients, frequency, t)
                results.append(result)
                progress.advance(task)

        print_comparison_table(results, console)

        # Print details for middle threshold (0.50)
        mid_result = results[len(results) // 2]
        print_detailed_clusters(mid_result, console)

        console.print("\n#### Observations")
        console.print("- Lower threshold = fewer, larger clusters")
        console.print("- Higher threshold = more, smaller clusters")
        console.print("- Tune based on your grouping needs")
    else:
        # Normalization mode
        console.print(f"\n[bold]Clustering at threshold {args.threshold}...[/bold]")
        result = cluster_at_threshold(embeddings, ingredients, frequency, args.threshold)

        console.print(f"Results: {result.num_clusters} clusters, avg size {result.avg_size:.1f}")
        print_detailed_clusters(result, console, min_size=3)

        # Build mapping and normalize
        mapping = build_ingredient_mapping(result.clusters)
        normalized_records, num_changed = normalize_records(records, mapping)

        # Write output
        with open(args.output, "w", encoding="utf-8") as f:
            for record in normalized_records:
                f.write(json.dumps(record) + "\n")

        console.print(f"\n[green]Normalized {len(normalized_records)} records to {args.output}[/green]")
        console.print(f"  Records with normalized ingredients: {num_changed}")
        console.print(f"  Unique clusters: {result.num_clusters}")

        # Optionally save mapping
        if args.mapping:
            with open(args.mapping, "w", encoding="utf-8") as f:
                json.dump(result.clusters, f, indent=2)
            console.print(f"  Cluster mapping saved to {args.mapping}")


if __name__ == "__main__":
    main()
