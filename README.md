# Steam Review Aspect-Based Sentiment Analysis (ABSA)

Aspect-Based Sentiment Analysis pipeline for English Steam game reviews (9 aspects: `gameplay`, `story`, `graphics`, `audio`, `performance_bugs`, `ui_ux`, `online_multiplayer`, `value_monetization`, `external_services`).

## Project Structure

- `configs/` — Crawl configurations (`crawl_games.json` for the 8-game multi-stream dataset).
- `src/crawl/` — Steam Web API crawlers (`crawl_bulk.py` for multi-game resumable bulk crawling, `crawl_pilot.py`, `extract_reviews.py`) and offline unit tests.
- `experiments/llm_prompting/` — Two-stage LLM prompting pipeline (`absa.py`, `pipeline_v3.py`, `pipeline_v31.py`), offline tests, and pilot v1.2 reference annotations.
- `notebooks/` — Reproducible EDA (`steam_absa_eda.ipynb`) and Colab Pro inference notebook (`steam_absa_qwen3_colab_v31.ipynb`).
- `data/` — Raw Steam API snapshots (`data/raw/`) and processed deduplicated datasets (`data/processed/`).

## Quick Start

### 1. Bulk Crawl Steam Reviews (8 Games, 2-Stream Sampling)

```powershell
# Using the crawl virtualenv
.\src\crawl\.venv\Scripts\python.exe src\crawl\crawl_bulk.py --config configs\crawl_games.json
```

Features:
- Uses Steam's `IUserReviewsService/GetAppReviews/v1/` API with retry & exponential backoff.
- Combines **two sampling streams** per game (`recent` + `helpful` over a 365-day window) with `purchase_type=1` (all purchase types, including paid & Free-to-Play games like Overwatch 2) and deduplicates by `recommendationid`.
- Saves raw page snapshots, per-game checkpoints (safe to resume if interrupted), a unified `data/processed/<run_name>/reviews_all.jsonl`, and a coverage summary report.

### 2. Run Offline Unit Tests

```powershell
python experiments\llm_prompting\test_pipeline_v3.py
python experiments\llm_prompting\test_pipeline_v31.py
python -m unittest discover -s src\crawl -p "test_*.py"
```
