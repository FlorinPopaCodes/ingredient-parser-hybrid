# Ingredient Parser Hybrid

A pipeline for extracting and normalizing food ingredient names from recipe strings. Uses CRF-based parsing with optional LLM verification and embedding-based clustering for normalization.

## Overview

```
Input: "1 pound finely ground beef tenderloin"
  ↓
[CRF Parser] → confidence: 0.72
  ↓
[LLM Verification] → "beef tenderloin"
  ↓
[Clustering] → normalized: "beef"
```

**Pipeline Steps:**

1. **CRF Parsing** - Fast extraction using `ingredient-parser-nlp` (~1000+ ingredients/sec)
2. **LLM Verification** - Optional fallback for low-confidence results using Ollama
3. **Clustering** - Normalize similar ingredients via embedding similarity

## Installation

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/FlorinPopaCodes/ingredient-parser-hybrid.git
cd ingredient-parser-hybrid
uv sync
```

For LLM verification, install [Ollama](https://ollama.ai/) and pull the model:

```bash
ollama pull llama3.2:3b
```

## Usage

### Prepare Your Data

Create a JSONL file with recipes. Each line should be a JSON object with an `ingredients` array:

```json
{"ingredients": ["1 cup butter, softened", "2 eggs", "1.5 cups flour"]}
{"ingredients": ["2 pounds chicken breast", "1 tablespoon olive oil"]}
```

### Run the Pipeline

```bash
# Step 1: CRF parsing with deduplication
uv run scripts/crf_to_jsonl.py your_recipes.jsonl -o parsed.jsonl

# Step 2: LLM verification for low-confidence items (requires Ollama)
uv run scripts/verify_crf.py parsed.jsonl -o verified.jsonl -t 0.80

# Step 3: Normalize via embedding clustering
uv run scripts/cluster_ingredients.py verified.jsonl -o normalized.jsonl -t 0.25
```

### Options

**crf_to_jsonl.py:**
- `-o, --output` - Output file path (default: `parsed_crf.jsonl`)

**verify_crf.py:**
- `-o, --output` - Output file path (default: `verified.jsonl`)
- `-t, --threshold` - Confidence threshold for LLM verification (default: 0.80)
- `--dry-run` - Preview what would be sent to LLM without calling

**cluster_ingredients.py:**
- `-o, --output` - Output file path (default: `normalized.jsonl`)
- `-t, --threshold` - Distance threshold for clustering (default: 0.25)
- `--mapping` - Save cluster mapping to JSON file
- `--model` - SentenceTransformer model (default: `all-MiniLM-L6-v2`)

## Output Format

Each pipeline step adds fields to the JSONL records:

```json
{
  "source": "1 cup butter, softened",
  "ingredients": ["butter"],
  "confidence": 0.98,
  "verified": true,
  "modified_ingredients": ["butter"],
  "normalized": ["butter"]
}
```

## Dependencies

- [ingredient-parser-nlp](https://github.com/strangetom/ingredient-parser) - CRF-based parsing
- [sentence-transformers](https://www.sbert.net/) - Embedding generation
- [scikit-learn](https://scikit-learn.org/) - Clustering
- [rich](https://rich.readthedocs.io/) - Progress bars
- [requests](https://requests.readthedocs.io/) - Ollama API calls

## License

MIT
