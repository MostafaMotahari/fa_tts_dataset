# Implementation Plan: Persian 500-Hour TTS Text Dataset Generator (`fa_tts_dataset`)

## Goal Description

Build a production-grade Python pipeline under `/home/mousiol/Projects/fa_tts_dataset` that uses the official `google-genai` SDK (`>= 3.8.0`) to batch-generate, validate, deduplicate, and track **500 hours** (~300,000 utterances, with `80h` studio and `1h` pilot presets) of Persian single-speaker Text-to-Speech training data in strict JSONL format.

The pipeline targets your confirmed design choices:
- **Schema**: Produces all 9 Section-1 keys (`id`, `category`, `register`, `tone`, `raw_text`, `normalized_text`, `diacritized_text`, `phonemes`, `word_count`) plus deterministic `duration_sec` (mapping `style` to `tone`).
- **Models & Pricing Tier**: Defaults to `gemini-3.5-flash-lite` using **Flex inference** (`service_tier="flex"`, 50% discount) and **Gemini Batch API** (50% discount, asynchronous JSONL jobs), with a built-in **`benchmark` command** to compare `gemini-3.5-flash-lite` vs `gemini-4-hydrogen` on pass rate, G2P accuracy, diacritic/ezafe fidelity, and projected 500h cost before running at full scale.
- **Category & Scale Distribution**: Defaults to **500 hours** (`80h` studio and `1h` pilot presets included), splitting Bucket 5 evenly (**5% `numeric`**, **5% `code_switch`**).

---

## User Review Required

> [!IMPORTANT]
> **Critical Prompt & Orthography Correction**: In your original specification text (`Section 2`), the examples `«میخواهم»`, `«خانهها»`, `«کتابهایم»`, and `«پسفردا»` appeared without the invisible ZWNJ character (`\u200c`), and `«خانهیِ ما»` appeared without ZWNJ between `ه` and `یِ`. In the system prompt sent to Gemini and in our deterministic normalizer/validator, we will explicitly include `\u200c` (`می‌خواهم`, `خانه‌ها`, `کتاب‌هایم`, `پس‌فردا`, `خانه‌یِ ما`) so the model is never given contradictory examples.

> [!NOTE]
> **Phonemes Punctuation & Unicode Conventions**:
> - `raw_text`, `normalized_text`, and `diacritized_text` will accept standard Persian question mark `؟` (`\u061f`) while `phonemes` strictly uses the 29 allowed phoneme tokens plus `|` and space-separated `.` `,` `?` `!` (e.g., `... d ɒ ɾ i ?`).
> - Lookalike ASCII `g` (`U+0067`) in `phonemes` will be deterministically normalized to IPA `ɡ` (`U+0261`) and counted as a repair metric, while forbidden digraphs (`sh`, `ch`, `kh`, `gh`, `zh`, `aa`, `ee`, `oo`) and trill `r` (`U+0072` instead of tap `ɾ` `U+027E`) will trigger row rejection.

> [!TIP]
> **Estimated Cost & Volume at 500h Scale**:
> At an average of ~6.0 seconds per utterance (5–22 words), 500 hours requires **~300,000 validated utterances** (~12,000 API batches at 25 rows/call). Assuming ~1,600 input tokens and ~5,200 output+thinking tokens per batch, `gemini-3.5-flash-lite` on Flex/Batch (50% off: \$0.15/1M input, \$1.25/1M output) costs roughly **~\$80–\$110** for the full 500h corpus (vs ~\$250–\$340 with `gemini-4-hydrogen` Flex/Batch). Running `fa-tts benchmark` on a 15-minute pilot first will verify whether `gemini-3.5-flash-lite` meets your diacritization and G2P accuracy bar or if specific categories (e.g., `g2p_trap`) should route to `gemini-4-hydrogen`.

---

## System Architecture

```mermaid
flowchart TD
    Cfg["Config & Quotas (1h / 80h / 500h)"] --> Planner["Combinatorial Seed Planner"]
    DB[("SQLite State & Dedup DB")] --> Planner
    Planner -->|"Batch Prompt + JSON Schema (25 rows)"| Engine{"Execution Mode"}
    Engine -->|"flex / standard (Interactions API)"| Inter["client.interactions.create"]
    Engine -->|"batch (Batch API JSONL)"| Batch["client.batches.create + Poll"]
    Inter --> Norm["Unicode & Confusable Normalizer"]
    Batch --> Norm
    Norm --> Val["Strict Persian Linguistic & G2P Validator"]
    Val -->|"Pass"| Dur["Phoneme-Weighted Duration Estimator"]
    Val -->|"Fail"| Quar["quarantine.jsonl (with error codes)"]
    Dur --> Dedup{"Normalized Hash & Prefix Throttler"}
    Dedup -->|"Unique"| Out["Sharded Output JSONL + Update SQLite"]
    Dedup -->|"Duplicate"| Quar
```

---

## Target Distribution & Defaults

| Category | Bucket Description | Target Share | Hours (`80h` Studio) | Hours (`500h` Scale) | Default Register Split (Colloquial / Formal) |
|---|---|---:|---:|---:|---|
| `narrative` | 1. Clean Narrative & General Prose | 45% | 36.0 h | 225.0 h | 15% / 85% |
| `g2p_trap` | 2. Phonetically Balanced & Orthographic Core | 18% | 14.4 h | 90.0 h | 20% / 80% |
| `dialogue` | 3. Structured Conversational Speech | 17% | 13.6 h | 85.0 h | 100% / 0% |
| `interrogative` | 4. Interrogative & Basic Prosodic Contours | 10% | 8.0 h | 50.0 h | 50% / 50% |
| `numeric` | 5a. Numbers, Dates, Quantities & Currency | 5% | 4.0 h | 25.0 h | 50% / 50% |
| `code_switch` | 5b. English Technical Loanwords & Acronyms | 5% | 4.0 h | 25.0 h | 60% / 40% |
| **Total** | | **100%** | **80.0 h** | **500.0 h** | |

---

## Proposed Changes

### Project Packaging & Environment

#### [NEW] [pyproject.toml](file:///home/mousiol/Projects/fa_tts_dataset/pyproject.toml)
- Python `>=3.12` (`.venv` currently runs Python `3.14.7`).
- Runtime dependencies: `google-genai>=3.8.0`, `pydantic>=2.10`, `pydantic-settings>=2.7`, `typer>=0.15`, `rich>=13.9`, `tenacity>=9.0`, `python-dotenv>=1.0`.
- Dev dependencies: `pytest>=8.3`, `pytest-asyncio>=0.25`, `ruff>=0.8`.
- Console entry point: `fa-tts = "fa_tts_dataset.cli:app"`.

#### [NEW] [.env.example](file:///home/mousiol/Projects/fa_tts_dataset/.env.example)
- Template for `GEMINI_API_KEY`, optional `FA_TTS_MODEL`, `FA_TTS_MODE`, `FA_TTS_OUTPUT_DIR`, `FA_TTS_CONCURRENCY`.

#### [NEW] [.gitignore](file:///home/mousiol/Projects/fa_tts_dataset/.gitignore)
- Excludes `.venv/`, `.env`, `output/`, `*.db`, `__pycache__/`, `.pytest_cache/`.

---

### Core Configuration, Schemas & Duration Estimation

#### [NEW] [config.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/config.py)
- Defines `ScalePreset` (`pilot=1.0h`, `studio=80.0h`, `scale=500.0h`), `CategoryQuota` with exact shares, ID prefixes (`narr`, `g2p`, `conv`, `intr`, `num`, `cs`), register ratios, and tone distributions.
- Supports per-category model overrides (e.g., default `gemini-3.5-flash-lite` globally, or `--category-model g2p_trap=gemini-4-hydrogen`).
- Tracks reference token pricing per model (`standard` vs `flex`/`batch` 50% discount) so live runs and benchmarks compute exact USD spend.

#### [NEW] [schemas.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/schemas.py)
- Defines `GeneratedUtterance` (the flat 9-field object returned by Gemini inside `GeneratedBatch(items: list[GeneratedUtterance])` for reliable constrained decoding without hitting grammar state-space limits) and `DatasetRow` (the exported 10-field object adding `duration_sec: float`).

```python
class GeneratedUtterance(BaseModel):
    id: str = Field(description="Sequential utterance ID placeholder, e.g. conv_00001")
    category: Category
    register: Register
    tone: Tone
    raw_text: str
    normalized_text: str
    diacritized_text: str
    phonemes: str
    word_count: int

class GeneratedBatch(BaseModel):
    items: list[GeneratedUtterance]

class DatasetRow(GeneratedUtterance):
    duration_sec: float
```

#### [NEW] [duration.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/duration.py)
- Computes deterministic `duration_sec` from the validated `phonemes` token sequence rather than raw word count alone:
  - Vowels (`æ e o ɒ i u`): `0.095s`
  - Consonants (23 phonemes): `0.068s`
  - Word boundary `|`: `0.020s`
  - Comma pause `,`: `0.240s`
  - Terminal pauses `. ? !`: `0.300s`
  - Base utterance onset/offset margin: `0.200s`
- Verified calibration: 5-word utterance (~28 phonemes) ≈ `2.5s`; 12-word utterance (~65 phonemes) ≈ `5.5s`; 22-word utterance (~120 phonemes) ≈ `9.8s`.

---

### Prompting & Combinatorial Diversity Engine

#### [NEW] [system_prompt.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/prompts/system_prompt.py)
- Canonical system instruction encoding all Persian computational linguist rules from your specification, with corrected ZWNJ examples (`می‌خواهم`, `خانه‌ها`, `کتاب‌هایم`, `پس‌فردا`, `خانه‌یِ ما`), explicit Unicode IPA reminders (`ɡ` vs `g`, `ɾ` vs `r`, `ʔ`, `ɒ`), and verified few-shot examples spanning all 6 categories.

#### [NEW] [seeds.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/prompts/seeds.py)
- Prevents LLM template collapse across 12,000+ batch requests by generating diverse `BatchPromptSpec` jobs:
  - **120+ domain/topic pairs** and **speaking personas** (audiobook narrator, podcast host, customer support, science explainer, daily conversation, etc.).
  - **Word-count bucket targets** per batch (e.g., 7 short 5–8w, 11 medium 9–14w, 7 long 15–22w) so sentence length isn't clustered around a single value.
  - **Dynamic `g2p_trap` curricula**: rotating pools of 80+ Persian homograph groups (`مِلک/مُلک/مَلِک`, `گُل/گِل`, `کِرم/کَرَم`, `دَور/دُور`, `شِکر/شُکر`, `مُهر/مِهر`), geminated tashdid words (`تلفّظ`, `متعدّد`, `معلّم`, `توجّه`), silent `و` after `خ` (`خواب`, `خواهر`, `خوش`, `خواستن`, `خواندن`), glottal stops (`ع`/`ء`/`ئ`), multi-link ezafe chains, and underrepresented phonemes (`ʒ`, `tʃ`, `dʒ`, `p`, `ɡ`) flagged by the live phoneme coverage histogram.
  - **Dynamic `numeric` & `code_switch` templates**: randomized Solar Hijri dates (`1340`–`1406`), 12h/24h times, decimals, percentages, Toman/Rial/USD/EUR amounts, physical units, and curated English tech/everyday loanwords & acronyms (`API`, `PDF`, `JSON`, `Docker`, `GPU`, `Python`, `Wi-Fi`, `USB-C`, `SSL`, `HTTP`, `SQL`, `Kubernetes`, etc.).
  - **Negative opener avoidance**: injects the top over-represented 2-word/3-word sentence prefixes from SQLite so Gemini avoids repeating common openers.

---

### Persian Linguistic & Phoneme Validator

#### [NEW] [persian_norm.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/validation/persian_norm.py)
- Deterministic character hygiene:
  - Converts Arabic `ك` (`\u0643`) -> `ک` (`\u06a9`), Arabic `ي` (`\u064a`) / `ى` (`\u0649`) -> `ی` (`\u06cc`), normalizes multiple spaces, strips stray tatweel `ـ` (`\u0640`), converts ASCII `?` in Persian text fields to Persian `؟` (`\u061f`).
  - Repairs safe ZWNJ omissions around `می` / `نمی` prefixes (whitelist/morphology-safe rules, e.g., `میخوام` -> `می‌خوام`, `نمیشه` -> `نمی‌شه`, `میخواهم` -> `می‌خواهم` — while still catching/flagging systemic failures).
  - Provides `strip_diacritics_and_ezafe(text)` for deterministic alignment checks between `normalized_text` and `diacritized_text`.

#### [NEW] [phonemes.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/validation/phonemes.py)
- Enforces the exact 29-phoneme inventory + `|`, `.`, `,`, `?`, `!`:
  - Vowels: `æ e o ɒ i u`
  - Consonants: `p b t d k ɡ q ʔ f v s z ʃ ʒ x h tʃ dʒ m n l ɾ j`
- Normalizes lookalike ASCII `g` -> `ɡ` (`U+0261`) with a repair warning flag, and strictly **rejects**:
  - Any unknown token, forbidden English digraph (`sh`, `ch`, `kh`, `gh`, `zh`, `aa`, `ee`, `oo`), or ASCII `r` (`U+0072`).
  - Invalid boundary structure (leading/trailing `|`, adjacent `| |`).
  - Silent `خو` violations (emitting `x v` for known silent-`و` words like `خواب`, `خوش`, `خواهر`, `خواست`, `خواند`).
  - Tashdid violations (if `diacritized_text` contains `ـّ` on consonant $C$, verify doubled `C C` exists in `phonemes`).

#### [NEW] [validator.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/validation/validator.py)
- End-to-end deterministic row validation returning `(is_valid, cleaned_row, errors, warnings)`:
  1. Enum checks (`category`, `register`, `tone`).
  2. `normalized_text` contains zero digits (`0-9`, `۰-۹`, `٠-٩`), zero Latin letters `[A-Za-z]`, and zero unexpanded symbols (`%`, `٪`, `/`, `:`, `$`, `@`, `+`, `=`).
  3. `word_count` is `5 <= wc <= 22` and matches actual Persian word tokenization of `normalized_text` (corrected deterministically if off by 1 due to ZWNJ).
  4. `diacritized_text` aligns structurally with `normalized_text` after stripping short vowels (`ـَ ـِ ـُ ـّ ـْ`) and ezafe markers (`یِ` / `ـِ`), and meets minimum diacritic density (`>= 0.45` short vowels/tashdid per word).
  5. Register purity checks: blocks colloquial verbs/particles (`می‌رم`, `نمی‌شه`, `بهم`, `واسه`, `می‌خوام`, `چطوری`) in `formal` rows, and blocks strictly literary morphology (`می‌روم`, `نمی‌شود`, `می‌خواهم`, `آیا` in `question_yes_no`, `لذا`, `بدین`) in `colloquial` rows.
  6. Tone structure checks: `question_yes_no` & `question_wh` end with `؟` in text and `?` in `phonemes`; `question_wh` contains a Wh-word; `corrective` contains contrast cues (`نه ...`, `منظورم ...`, `گفتم ...`, comma-separated correction).
  7. Category sanity checks: `numeric` raw_text has digits/symbols/dates/units; `code_switch` raw_text contains Latin loanwords/acronyms that are transliterated in `normalized_text`.

---

### Gemini API Clients (Interactions Flex/Standard & Batch API)

#### [NEW] [client.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/gemini/client.py)
- Uses the Interactions API (`google-genai >= 3.8.0`):
  ```python
  interaction = client.interactions.create(
      model=model,
      system_instruction=system_prompt,
      input=user_prompt,
      store=False,
      service_tier="flex" if mode == "flex" else "standard",
      generation_config={"thinking_level": thinking_level},
      response_format={
          "type": "text",
          "mime_type": "application/json",
          "schema": GeneratedBatch.model_json_schema(),
      },
  )
  batch = GeneratedBatch.model_validate_json(interaction.output_text)
  ```
- Bounded async worker pool (`asyncio.Semaphore` + `tenacity` exponential backoff on `429`/`503`/transient timeouts, extended HTTP timeout for Flex inference).
- Extracts token usage (`input_tokens`, `output_tokens`, `thought_tokens`) from `interaction.usage` for live cost tracking.

#### [NEW] [batch_api.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/gemini/batch_api.py)
- Asynchronous **Gemini Batch API** workflow (50% cost discount, 24h SLO, chunked into configurable job sizes e.g. 500–2,000 batch requests per uploaded JSONL file):
  - `build_batch_jsonl(...)`: writes `{"key": "<batch_key>", "request": {"contents": [...], "systemInstruction": ..., "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": ..., "thinkingConfig": {"thinkingLevel": ...}}}}` lines.
  - `submit_batch_job(...)`: uploads JSONL via `client.files.upload(..., config={"mime_type": "jsonl"})` and starts `client.batches.create(model=..., src=uploaded.name, config=...)`, storing the `batches/...` job ID and prompt metadata in SQLite.
  - `collect_batch_jobs(...)`: polls `client.batches.get(...)`, downloads `JOB_STATE_SUCCEEDED` output JSONL via `client.files.download(...)`, runs the full validator + deduplicator + SQLite writer, and records rejected/failed request stats.

---

### Persistence, Deduplication, Export & CLI

#### [NEW] [state_db.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/storage/state_db.py)
- SQLite database (`output/<run>/state.db`) storing:
  - `accepted_hashes(sha256 PRIMARY KEY, category, register, tone, duration_sec, opener_3gram)`
  - `phoneme_counts(phoneme PRIMARY KEY, count)` (drives live phoneme coverage balancing)
  - `api_calls(call_id, mode, model, category, input_tokens, output_tokens, thought_tokens, cost_usd, accepted_rows, rejected_rows, latency_ms, created_at)`
  - `batch_jobs(job_name PRIMARY KEY, status, model, request_count, created_at, collected_at)`

#### [NEW] [exporter.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/storage/exporter.py)
- Streams validated `DatasetRow` entries into per-category JSONL shards (`output/<run>/shards/<category>.jsonl`) and merged `output/<run>/dataset.jsonl`, plus `quarantine.jsonl`.
- Provides stratified `export` (e.g., 98% train / 1% val / 1% test splits, verifying exact category/register balance and writing `stats.json`).

#### [NEW] [cli.py](file:///home/mousiol/Projects/fa_tts_dataset/src/fa_tts_dataset/cli.py)
- Clean `typer` CLI commands:
  - `fa-tts benchmark --preset 0.25h --models gemini-3.5-flash-lite,gemini-4-hydrogen`: runs identical seeded batches on both models, runs strict validation, and outputs pass rates, phoneme/diacritic quality metrics, cost projections for 80h & 500h, and side-by-side sample rows.
  - `fa-tts generate --preset pilot|studio|scale --mode flex|standard --model gemini-3.5-flash-lite`: runs resumable concurrent generation until every category meets its hour target (automatically scheduling backfill batches for rejected/duplicate rows).
  - `fa-tts batch-submit --preset studio|scale --chunk-requests 1000`: generates & submits chunked Gemini Batch API jobs (50% discount) to cover remaining hour quotas.
  - `fa-tts batch-collect`: polls active Batch API jobs, downloads completed JSONL results, runs validation/dedup, updates progress, and reports any remaining shortfall.
  - `fa-tts validate <jsonl_path>`: runs the full offline validator and coverage report on any existing JSONL file.
  - `fa-tts stats` & `fa-tts export`: prints category hours, register/tone distribution, 29-phoneme coverage, and exports stratified train/val/test JSONL files.

---

## Verification Plan

### Automated Tests
Run offline unit & integration tests (all mocked — zero live API calls required):
```bash
.venv/bin/python -m pytest -v
```
Tests will cover:
1. `test_config.py`: Verifies `pilot` (1h), `studio` (80h), `scale` (500h) targets sum cleanly to 45% / 18% / 17% / 10% / 5% / 5%.
2. `test_duration.py`: Verifies phoneme-weighted `duration_sec` produces ~2.5s–10.0s across 5–22 word sequences and rejects empty phonemes.
3. `test_persian_norm.py`: Verifies `ك`->`ک`, `ي`->`ی`, ZWNJ preservation (`می‌خواهم`, `خانه‌ها`, `کتاب‌هایم`, `خانه‌یِ ما`), and diacritic-stripped alignment.
4. `test_phonemes.py`: Verifies 29-phoneme allowlist, ASCII `g`->`ɡ` repair, rejection of `r`, `sh`, `ch`, `kh`, `gh`, `zh`, silent-`خو` (`x v ɒ b` rejected), and tashdid gemination enforcement (`تَلَفُّظ` requires `f f`).
5. `test_validator.py`: Tests valid & invalid rows across all 6 categories, register leaks (`formal` vs `colloquial`), unexpanded digits/English tokens in `normalized_text`, Wh-question/yes-no question rules, and corrective contrast rules.
6. `test_seeds.py`: Verifies seed generation mixes topics, length buckets, homographs, numeric/date templates, and loanwords deterministically without duplicate seed collisions.
7. `test_storage.py`: Verifies SQLite hash deduplication, resume after partial run, phoneme coverage counters, and stratified JSONL export.
8. `test_gemini_client_mock.py`: Verifies Interactions API payload construction (`service_tier="flex"`, `store=False`, `response_format` JSON Schema), Batch API JSONL request generation, retry handling, and token cost calculation using mocked SDK responses.

### Live Pilot & Benchmark Verification (Manual / Requires `GEMINI_API_KEY`)
Once you set `GEMINI_API_KEY` in `.env`, verify end-to-end quality and cost before committing to 80h/500h:
1. Run `fa-tts benchmark --hours 0.25 --models gemini-3.5-flash-lite,gemini-4-hydrogen --mode flex` to generate ~150 utterances per model across all 6 categories.
2. Inspect `output/benchmark_*/summary.json` and `samples.md` to confirm:
   - Pass rate, diacritic density, ezafe accuracy, and G2P phoneme accuracy on `gemini-3.5-flash-lite` vs `gemini-4-hydrogen`.
   - Projected total USD cost at `80h` and `500h`.
3. Run `fa-tts generate --preset pilot --mode flex` (1 hour ≈ 600 utterances) to confirm resumable SQLite state, deduplication, and `stats` / `export` outputs.
