# Persian 500h TTS Dataset Generator (`fa_tts_dataset`)

Generates, validates, deduplicates, and tracks up to **500 hours** (~300,000 utterances) of Persian single-speaker TTS training text, normalized forms, diacritized forms, and strict 29-phoneme IPA transcriptions using a Gemini-compatible Interactions provider (`google-genai >= 3.8.0`).

## Category Distribution

| Category | Bucket | Share | 80h Studio | 500h Scale |
|---|---|---:|---:|---:|
| `narrative` | 1. Clean Narrative & General Prose | 45% | 36.0 h | 225.0 h |
| `g2p_trap` | 2. Phonetically Balanced & Orthographic Core | 18% | 14.4 h | 90.0 h |
| `dialogue` | 3. Structured Conversational Speech | 17% | 13.6 h | 85.0 h |
| `interrogative` | 4. Interrogative & Basic Prosodic Contours | 10% | 8.0 h | 50.0 h |
| `numeric` | 5a. Numbers, Dates, Units & Currency | 5% | 4.0 h | 25.0 h |
| `code_switch` | 5b. Loanwords & Acronyms in Persian Syntax | 5% | 4.0 h | 25.0 h |

## Docker with one Interactions-compatible provider

Run `docker compose` from this directory. The `generator` container calls
`http://proxy-server:8000` on a private Docker network (`POST /v1/interactions`,
`POST /v1beta/interactions`, and `WebSocket /ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent`).
Only `proxy-server` can reach the provider. Neither service publishes a host port.
The proxy has `GET /health` alongside those three relay routes and keeps no database.
The generator keeps its resumable SQLite state, audio `.wav` files, and JSONL manifests under
`./output/<run-name>/`.

### Configuration

Set these values in the root `.env`. Use the provider's API root with or without
a trailing `/v1`. The proxy appends the Interactions path.

```dotenv
PROVIDER_BASE_URL=https://provider.example/v1
FA_TTS_MODEL=your-model-id
FA_TTS_CONCURRENCY=4
```

The upstream must accept the Gemini Interactions request format, including
`x-goog-api-key`, `store=false`, structured JSON output and the selected service tier.
Model names pass through unchanged. The built-in price estimates only cover the
Gemini model IDs in `config.py`. Consult your provider's billing for custom models.

The local files below are ignored by Git. On a fresh checkout, create them once
with the following commands. Existing files are preserved.

```bash
mkdir -p secrets
chmod 700 secrets
(umask 077
 touch secrets/provider_key.txt secrets/proxy.txt
 test -s secrets/relay_token.txt || python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > secrets/relay_token.txt
)
```

| File | Contents |
|---|---|
| `secrets/provider_key.txt` | One or more active provider keys, one per line (`#` comments and blank lines ignored). Edit the file to add or remove keys for new requests without restarting. |
| `secrets/proxy.txt` | Optional HTTP, HTTPS, or SOCKS5 proxy URLs with ports, one per line. Leave the file empty for a direct connection. |
| `secrets/relay_token.txt` | Random local token shared by the two containers. Only the proxy can read the upstream keys and proxy URLs. |

Use addresses reachable from the proxy container. Inside that container,
`127.0.0.1` refers to the container itself. Outbound proxy pools stay pinned
until restart, and a failed proxy never falls back to a direct connection.
Each provider key is stickily bound to one outbound proxy using Rendezvous hashing
(keeping 1 key per proxy whenever enough proxies are configured, and preserving
existing key-to-proxy bindings across `provider_key.txt` updates). Requests are
balanced across healthy keys; a `429` or `401`/`403` places only that key in
cooldown/quarantine and fails over to another healthy key, returning `429` only
when all keys are rate-limited.

### Run a small pilot

```bash
docker compose build
docker compose up -d --wait proxy-server
docker compose run --rm generator generate --run-name pilot --preset pilot --mode standard --max-calls 6
docker compose run --rm --no-deps generator stats --run-name pilot --preset pilot
```

Repeat the generation command without `--max-calls 6` to finish the pilot.
For comparisons use `docker compose run --rm generator benchmark --models model-a,model-b --mode standard`.
Recreate the relay with `docker compose up -d --force-recreate proxy-server` after
changing the base URL, outbound proxy or local token. Run `docker compose down`
to stop the relay. The separate Gemini file upload and Batch API commands use
direct Gemini access outside Compose.

## Crash recovery and backups

For a normal restart, rerun `generate` with the **same run name, preset or hours, and model settings**.
The generator reads committed durations by category and requests only the remaining work.
A missed request can leave a gap in prompt seed numbers. The generator assigns accepted
sentence IDs inside the transaction, so a rollback does not consume sentence IDs.

- Each run stores complete accepted rows, rejected and duplicate payloads, IDs, phoneme counts
  and API usage in `output/<run-name>/state.db`. SQLite commits each response as a unit
  using WAL with full synchronization. Replaying a committed batch key has no effect.
- Keep the database and any `state.db-wal` and `state.db-shm` files together. Use the
  backup command to copy a running database. Keep the run on a local filesystem that
  supports SQLite locking, POSIX file locks and durable writes.
- Opening a run for writing checks SQLite and rebuilds `dataset.jsonl`, category shards
  and `quarantine.jsonl` from the database. This repairs incomplete appends and overwrites
  manual edits to generated files. Store curated data separately. Rebuilding takes time
  and temporary disk space proportional to the dataset. Run `export` again to refresh splits.
- One writer can use a run at a time. `stats` and `backup` remain available during generation.
  The OS releases the writer lock when the process exits. Leave `.writer.lock` in place.
- Ctrl+C and SIGTERM stop new scheduling in `generate` and allow up to five seconds
  for outstanding requests to finish before cancellation. Docker allows 30 seconds for shutdown.
  A request interrupted before its local commit may still have been billed by the provider.
  For the separate Batch API, check remote jobs before resubmitting after an interrupted upload.
- For older runs, the first writer saves the old metadata in `backups/before-migration.db`
  and imports complete rows from the merged file and shards. Keep the original JSONL files
  until the upgrade succeeds. Missing or conflicting accepted text stops migration without
  replacing those files. A metadata-only database cannot reconstruct missing sentences.

### Offline commands

These commands work without a provider connection. Outside Docker use `.venv/bin/fa-tts`
in place of `docker compose run --rm --no-deps generator`.

```bash
# Save a verified standalone database snapshot, even while generation is running.
docker compose run --rm --no-deps generator backup --run-name pilot

# With the writer stopped, rebuild JSONL and stats without generating new data.
docker compose run --rm --no-deps generator recover --run-name pilot

# Restore into a new directory, leaving the original untouched.
# Replace the example path with the snapshot path printed by backup.
docker compose run --rm --no-deps generator recover --run-name pilot_restored \
  --from-backup output/pilot/backups/manual-EXAMPLE.db
```

Automatic snapshots run after a committed batch when 30 minutes have elapsed
and at the end of a generation run that dispatched work. The two newest automatic
snapshots are retained in `output/<run-name>/backups/`. Manual snapshots are kept until
you remove them. Copy important snapshots to a separate disk for protection against disk loss.
The pre-migration metadata file is for rollback with the original files and cannot be restored
as a standalone dataset.

## Direct Gemini setup outside Docker

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...
.venv/bin/pip install -e ".[dev]"
```

## Async generation

Set `GEMINI_API_KEY` in your local `.env` to a key issued for this application.
Gemini [applies rate limits per project](https://ai.google.dev/gemini-api/docs/rate-limits).
Check your [available quota in AI Studio](https://aistudio.google.com/rate-limit) before setting the pace.

For example, if the project has capacity for 30 requests per minute, try a short run with up to four simultaneous requests.

```bash
.venv/bin/fa-tts generate --run-name pilot_1h --preset pilot \
  --concurrency 4 --requests-per-minute 30 --max-calls 12
```

- `--concurrency` (`FA_TTS_CONCURRENCY`, default 8) limits simultaneous prompt batches. As each finishes, the generator starts another if a category still needs work.
- `--requests-per-minute` spaces starts across workers, including application retries. At 30, one request can start every two seconds. Set `FA_TTS_REQUESTS_PER_MINUTE` to pace both `generate` and `benchmark`. By default there is no fixed spacing. This control is local to one process and does not track token or daily quotas.
- `--max-calls` caps prompt batches for this invocation. Retries can add API calls. Run the same command without that flag to resume from SQLite.

## Quick Commands

1. **Benchmark `gemini-3.5-flash-lite` vs `gemini-4-hydrogen` on a 15-minute pilot:**
   ```bash
   .venv/bin/fa-tts benchmark --hours 0.25 --models gemini-3.5-flash-lite,gemini-4-hydrogen --mode flex
   ```
2. **Run a 1-hour resumable pilot (`Flex` tier, 50% discount):**
   ```bash
   .venv/bin/fa-tts generate --run-name pilot_1h --preset pilot --mode flex
   ```
3. **Run 80h studio or 500h full-scale generation:**
   ```bash
   .venv/bin/fa-tts generate --run-name fa_tts_500h --preset scale --mode flex
   # Or route g2p_trap specifically to gemini-4-hydrogen:
   .venv/bin/fa-tts generate --run-name fa_tts_500h --preset scale --category-model g2p_trap=gemini-4-hydrogen
   ```
4. **Use asynchronous Batch API (50% discount, 24h turnaround):**
   ```bash
   .venv/bin/fa-tts batch-submit --run-name fa_tts_500h_batch --preset scale --chunk-requests 1000
   .venv/bin/fa-tts batch-collect --run-name fa_tts_500h_batch --preset scale
   ```
5. **Inspect stats, validate offline JSONL, or export stratified splits:**
   ```bash
   .venv/bin/fa-tts stats --run-name fa_tts_500h
   .venv/bin/fa-tts validate output/fa_tts_500h/dataset.jsonl
   .venv/bin/fa-tts export --run-name fa_tts_500h
   ```

## Audio Synthesis (Gemini 4 Live & Gemini 3.8 TTS)

Convert validated utterances in an existing run (`output/<run-name>/state.db`) into **24 kHz 16-bit mono WAV** files under `output/<run-name>/audio/<category>/<id>.wav`, with resumable state in `output/<run-name>/audio_state.db` and `audio_manifest.jsonl`.

Run separate categories with `gemini-4-live` (Live WebSocket API) or dedicated TTS models (`gemini-3.8-flash-tts`, `gemini-3.8-flash-lite-tts` via `v1beta` Interactions) through the proxy:

```bash
docker compose up -d --wait --build proxy-server

# Non-challenging prose with Gemini 4 Live (reads normalized_text by default)
docker compose run --rm generator generate-audio \
  --run-name pilot \
  --category narrative \
  --model gemini-4-live \
  --voice Kore \
  --max-items 10

# Challenging categories with dedicated Gemini 3.8 Flash TTS
docker compose run --rm generator generate-audio \
  --run-name pilot \
  --category g2p_trap,numeric,code_switch \
  --model gemini-3.8-flash-tts \
  --voice Kore

# Or override models per category in a single run
docker compose run --rm generator generate-audio \
  --run-name pilot \
  --model gemini-4-live \
  --category-model g2p_trap=gemini-3.8-flash-tts \
  --category-model numeric=gemini-3.8-flash-tts

# Monitor audio progress, cost, and top QA/API errors
docker compose run --rm --no-deps generator audio-stats --run-name pilot

# Offline backup / manifest recovery
docker compose run --rm --no-deps generator audio-backup --run-name pilot
docker compose run --rm --no-deps generator audio-recover --run-name pilot
```
