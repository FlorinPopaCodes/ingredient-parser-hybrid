# Ingredient Parser Hybrid

Hybrid ingredient parser that extracts food ingredient names from recipe strings using a two-phase approach: CRF (fast, ~80% accurate) with LLM fallback for low-confidence results.

## Quick Start

```bash
# Install dependencies
uv sync

# Pipeline approach (recommended):
# Step 1: CRF parsing with deduplication
uv run scripts/crf_to_jsonl.py data/recipes_100.jsonl -o parsed_crf.jsonl

# Step 2: LLM verification for low-confidence items
uv run scripts/verify_crf.py parsed_crf.jsonl -o verified.jsonl -t 0.80

# Step 3: Normalize via embedding clustering
uv run scripts/cluster_ingredients.py verified.jsonl -o normalized.jsonl -t 0.30

# Legacy: All-in-one hybrid parser
uv run python parse_ingredients_hybrid.py data/recipes_100.jsonl -o parsed_hybrid.csv
```

## Architecture

```
Input: "1 pound finely ground beef tenderloin"
        ↓
   [CRF Parser] → confidence: 0.72 (below 0.80 threshold)
        ↓
   [LLM Fallback] → "beef tenderloin" (confidence: 0.95)
        ↓
Output CSV: input, output, confidence, method
```

### Phase 1: CRF Parser
- Uses `ingredient-parser-nlp` library
- Fast batch processing (~1000+ ingredients/sec)
- Returns parsed name + confidence score

### Phase 2: LLM Fallback
- Triggers when CRF confidence < 0.80
- Uses local Ollama with `llama3.2:3b` model
- JSON-formatted few-shot prompting
- Handles compound ingredients, alternatives, non-food items

## Key Files

| File | Purpose |
|------|---------|
| `parse_ingredients_hybrid.py` | Main hybrid parser script |
| `parse_ingredients.py` | CRF-only parser for comparison |
| `scripts/crf_to_jsonl.py` | Pipeline step 1: CRF → JSONL streaming output |
| `scripts/verify_crf.py` | Pipeline step 2: LLM verification for low-confidence items |
| `scripts/cluster_ingredients.py` | Pipeline step 3: Normalize via embedding clustering |
| `test_improved_prompt.py` | LLM prompt test cases |
| `data/recipes_*.jsonl` | Input recipe data (100, 10k, all) |
| `parsed_*.csv` | Output results sorted by confidence |

## Data Format

**Input JSONL:**
```json
{"ingredients": ["1 cup butter, softened", "2 eggs"], ...}
```

**Output CSV:**
```csv
input,output,confidence,method
"1 cup butter, softened",butter,0.9821,crf
"2 eggs",eggs,0.9654,crf
```

## Configuration

Constants in `parse_ingredients_hybrid.py`:
- `CONFIDENCE_THRESHOLD = 0.80` - LLM fallback trigger
- `LLM_MODEL = "llama3.2:3b"` - Ollama model
- `OLLAMA_URL = "http://localhost:11434/api/generate"`
- `MAX_RETRIES = 2` - LLM retry attempts

## Roadmap

Pipeline evolution:

1. ✅ **CRF → JSONL** - `scripts/crf_to_jsonl.py` outputs `{ source, ingredients, confidence }`
2. ✅ **LLM verification** - `scripts/verify_crf.py` verifies low-confidence items → `{ verified, modified_ingredients }`
3. ✅ **Normalize & cluster** - `scripts/cluster_ingredients.py` groups similar ingredients → `{ normalized }`

## Dependencies

- `ingredient-parser-nlp` - CRF-based ingredient parser
- `transformers`, `torch` - ML infrastructure
- `rich` - Progress bars and formatting
- `requests` - Ollama API calls

## Requirements

- Python 3.10+
- Ollama running locally (for hybrid mode)
- `uv` package manager
