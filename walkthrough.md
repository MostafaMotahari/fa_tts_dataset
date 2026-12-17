# Walkthrough: Persian 500-Hour TTS Dataset Generator (`fa_tts_dataset`)

## Summary of Changes

Implemented the complete Python package under `/home/mousiol/Projects/fa_tts_dataset` using `google-genai==3.10.0`, Pydantic v2, SQLite WAL persistence, and Typer/Rich CLI tooling.

### Core Configuration, Schemas & Duration
- [pyproject.toml](file:///home/mousiol/Projects/fa_tts_dataset/pyproject.toml), [.env.example](file:///home/mousiol/Projects/fa_tts_dataset/.env.example), [.gitignore](file:///home/mousiol/Projects/fa_tts_dataset/.gitignore), [README.md](file:///home/mousiol/Projects/fa_tts_dataset/README.md): Package setup (`fa-tts` console entrypoint), runtime/dev dependencies (including `socksio` for SOCKS proxy compatibility), and usage docs.
- [schemas.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/schemas.py): Defines `GeneratedUtterance`, `GeneratedBatch`, `DatasetRow` (the 9 Section-1 keys plus `duration_sec`), `ValidationResult`, and the canonical 29-phoneme IPA + pause/boundary constants.
- [config.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/config.py): Scale presets (`pilot`: 1h, `studio`: 80h, `scale`: 500h), exact target category distributions (`narrative`: 45%, `g2p_trap`: 18%, `dialogue`: 17%, `interrogative`: 10%, `numeric`: 5%, `code_switch`: 5%), verified USD pricing for `gemini-3.5-flash-lite` and `gemini-4-hydrogen`, and `AppSettings`.
- [duration.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/duration.py): Phoneme-weighted `estimate_duration_sec` combining vowel, consonant, word boundary (`|`), comma (`,`), and terminal (`. ? !`) durations.

### Prompting & Diversity Engine
- [system_prompt.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/prompts/system_prompt.py): Canonical Persian computational linguist system prompt with corrected ZWNJ examples (`می‌خواهم`, `خانه‌ها`, `کتاب‌هایم`, `پس‌فردا`, `خانه‌یِ ما`), explicit Unicode IPA guidance (`ɡ`, `ɾ`, `ʔ`, `ɒ`), and 6 verified few-shot examples.
- [seeds.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/prompts/seeds.py): Combinatorial `SeedPlanner` rotating topics, conversational scenarios, homograph groups, tashdid/silent-`خو` traps, Solar Hijri dates/times/units, English tech loanwords, underrepresented phoneme boosts, and overused opener avoidance.

### Persian Normalization & Validation
- [persian_norm.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/validation/persian_norm.py): Normalizes Arabic `ك`/`ي`/`ى` to Persian `ک`/`ی`, converts trailing `?` to `؟`, repairs unambiguous missing ZWNJ patterns without corrupting nouns like `میدان`, strips diacritics/ezafe markers for alignment checking, and computes canonical dedup hashes.
- [phonemes.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/validation/phonemes.py): Enforces the 29-phoneme IPA allowlist, normalizes ASCII `g` to `ɡ` (`U+0261`) with warnings, rejects English digraphs and ASCII `r`, enforces silent `و` after `خ`, and checks tashdid (`ـّ`) consonant gemination.
- [validator.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/validation/validator.py): Multi-stage `validate_utterance` checking normalized text purity (no digits/Latin/symbols), 5–22 word bounds, diacritized-vs-normalized alignment, diacritic density, formal/colloquial register isolation, tone/question rules, and category invariants.

### Gemini Clients, Storage, Pipeline & CLI
- [client.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/gemini/client.py): `GeminiInteractionsClient` wrapping `client.aio.interactions.create` (`service_tier="flex"` or `"standard"`, `store=False`, `response_format` JSON Schema, `thinking_level`), retry backoff via `tenacity`, non-double-counting token usage extraction, and proxy scheme normalization when `ALL_PROXY=socks://...` is present in the environment.
- [batch_api.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/gemini/batch_api.py): `BatchJobManager` generating `GenerateContentRequest` JSONL files, uploading via `client.files.upload`, submitting via `client.batches.create`, polling, downloading results, and ingesting through the shared validator.
- [state_db.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/storage/state_db.py) & [exporter.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/storage/exporter.py): SQLite WAL deduplication/quota/phoneme/batch-job tracker, sharded JSONL writer, `quarantine.jsonl` error logger, and stratified train/val/test splitter.
- [pipeline.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/pipeline.py) & [cli.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/cli.py): Shared `ingest_batch_items`, resumable concurrent generation runner, side-by-side multi-model benchmark (`benchmark`), and Typer CLI (`generate`, `batch-submit`, `batch-collect`, `benchmark`, `validate`, `stats`, `export`).

---

## Verification Results

All automated checks passed after the final edits using mocked Gemini SDK responses (no live Gemini API calls were executed without a `GEMINI_API_KEY`):

- **Test suite**: `.venv/bin/python -m pytest -v` → **30 passed in 2.78s** across:
  - [test_config.py](file:///home/mousiol/Projects/fa_tts_dataset/tests/test_config.py) (3 tests)
  - [test_duration.py](file:///home/mousiol/Projects/fa_tts_dataset/tests/test_duration.py) (3 tests)
  - [test_persian_norm.py](file:///home/mousiol/Projects/fa_tts_dataset/tests/test_persian_norm.py) (4 tests)
  - [test_phonemes.py](file:///home/mousiol/Projects/fa_tts_dataset/tests/test_phonemes.py) (6 tests)
  - [test_validator.py](file:///home/mousiol/Projects/fa_tts_dataset/tests/test_validator.py) (6 tests)
  - [test_seeds.py](file:///home/mousiol/Projects/fa_tts_dataset/tests/test_seeds.py) (1 test)
  - [test_storage.py](file:///home/mousiol/Projects/fa_tts_dataset/tests/test_storage.py) (1 test)
  - [test_gemini_client_mock.py](file:///home/mousiol/Projects/fa_tts_dataset/tests/test_gemini_client_mock.py) (4 tests)
  - [test_cli.py](file:///home/mousiol/Projects/fa_tts_dataset/tests/test_cli.py) (2 tests)
- **Linter**: `.venv/bin/ruff check src tests` → **All checks passed!**
- **CLI entrypoint**: `.venv/bin/fa-tts --help` exited with code `0`.

## Next Step (Live Benchmark)

Add your API key to `.env` (`cp .env.example .env`) and run the 15-minute model benchmark before launching the 80h/500h corpus generation:
```bash
.venv/bin/fa-tts benchmark --hours 0.25 --models gemini-3.5-flash-lite,gemini-4-hydrogen --mode flex
```
