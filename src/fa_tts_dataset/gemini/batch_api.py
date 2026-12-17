"""Asynchronous Gemini Batch API (50%-discount JSONL) builder, submitter, and collector."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from fa_tts_dataset.config import ThinkingLevel
from fa_tts_dataset.gemini.client import compute_billable_output_tokens, strip_json_fences
from fa_tts_dataset.pipeline import ingest_batch_items
from fa_tts_dataset.prompts.seeds import BatchPromptSpec
from fa_tts_dataset.prompts.system_prompt import SYSTEM_PROMPT
from fa_tts_dataset.schemas import Category, GeneratedBatch
from fa_tts_dataset.storage.durable import atomic_path, atomic_text
from fa_tts_dataset.storage.exporter import DatasetExporter
from fa_tts_dataset.storage.state_db import StateDB

COMPLETED_BATCH_STATES = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    }
)


@dataclass(frozen=True, slots=True)
class BatchCollectSummary:
    """Aggregated outcome after collecting one Batch API job."""

    job_name: str
    status: str
    accepted: int
    rejected: int
    duplicates: int
    added_hours: float


def build_batch_request_line(
    spec: BatchPromptSpec,
    *,
    thinking_level: ThinkingLevel = "low",
) -> dict[str, Any]:
    """Construct one JSONL request entry compatible with Gemini Batch API."""
    return {
        "key": spec.batch_key,
        "request": {
            "contents": [{"role": "user", "parts": [{"text": spec.user_prompt}]}],
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": GeneratedBatch.inline_json_schema(),
                "thinkingConfig": {"thinkingLevel": thinking_level.upper()},
            },
        },
    }


def parse_batch_output_line(
    line_obj: dict[str, Any],
) -> tuple[str, list[Any], int, int, int, str | None]:
    """Parse one output JSONL line from a completed Batch API job.

    Returns (key, raw_items, input_tokens, billable_output_tokens, thought_tokens, error_msg).
    """
    key = str(line_obj.get("key", ""))
    if "error" in line_obj and line_obj["error"]:
        return key, [], 0, 0, 0, json.dumps(line_obj["error"], ensure_ascii=False)
    if "status" in line_obj and "response" not in line_obj:
        return key, [], 0, 0, 0, json.dumps(line_obj["status"], ensure_ascii=False)

    response = line_obj.get("response", {})
    usage = response.get("usageMetadata", {}) or {}
    in_tok = int(usage.get("promptTokenCount", 0) or 0)
    cand_tok = int(usage.get("candidatesTokenCount", 0) or 0)
    thought_tok = int(usage.get("thoughtsTokenCount", 0) or 0)
    total_tok = usage.get("totalTokenCount")
    billable_out = compute_billable_output_tokens(in_tok, cand_tok, thought_tok, total_tok)

    candidates = response.get("candidates") or []
    if not candidates:
        return key, [], in_tok, billable_out, thought_tok, "missing_candidates"

    parts = candidates[0].get("content", {}).get("parts") or []
    text_chunks = [str(p["text"]) for p in parts if isinstance(p, dict) and "text" in p]
    if not text_chunks:
        return key, [], in_tok, billable_out, thought_tok, "empty_response_text"

    raw_json = strip_json_fences("".join(text_chunks))
    try:
        parsed = json.loads(raw_json)
        if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            return key, parsed["items"], in_tok, billable_out, thought_tok, None
        if isinstance(parsed, list):
            return key, parsed, in_tok, billable_out, thought_tok, None
        return key, [], in_tok, billable_out, thought_tok, "unexpected_json_shape"
    except Exception as exc:
        return key, [], in_tok, billable_out, thought_tok, f"json_parse_error:{exc}"


class BatchJobManager:
    """Manages writing JSONL batch inputs, submitting jobs, polling, and validating results."""

    def __init__(
        self,
        client: genai.Client,
        run_dir: Path,
        db: StateDB,
        exporter: DatasetExporter,
    ) -> None:
        self._client = client
        self._run_dir = run_dir
        self._batches_dir = run_dir / "batch_jobs"
        self._batches_dir.mkdir(parents=True, exist_ok=True)
        self._db = db
        self._exporter = exporter

    def submit_specs(
        self,
        specs: list[BatchPromptSpec],
        *,
        model: str,
        display_name: str,
        thinking_level: ThinkingLevel = "low",
    ) -> str:
        """Write specs to JSONL, upload via File API, submit Batch API job, and record in SQLite."""
        if not specs:
            raise ValueError("Cannot submit an empty batch job")

        jsonl_path = self._batches_dir / f"{display_name}.jsonl"
        with atomic_text(jsonl_path) as f:
            for spec in specs:
                req = build_batch_request_line(spec, thinking_level=thinking_level)
                f.write(json.dumps(req, ensure_ascii=False) + "\n")

        uploaded = self._client.files.upload(
            file=str(jsonl_path),
            config=types.UploadFileConfig(display_name=display_name, mime_type="jsonl"),
        )
        batch_job = self._client.batches.create(
            model=model,
            src=uploaded.name,
            config=types.CreateBatchJobConfig(display_name=display_name),
        )
        job_name = str(batch_job.name)
        state_str = str(batch_job.state.name if hasattr(batch_job.state, "name") else batch_job.state)

        self._db.register_batch_job(
            job_name=job_name,
            model=model,
            display_name=display_name,
            status=state_str,
            request_count=len(specs),
            input_jsonl_path=str(jsonl_path),
            batch_keys=[(s.batch_key, s.category) for s in specs],
        )
        return job_name

    def refresh_job_status(self, job_name: str) -> tuple[str, str | None]:
        """Poll Batch API status and return (state_name, dest_file_name)."""
        job = self._client.batches.get(name=job_name)
        state = str(job.state.name if hasattr(job.state, "name") else job.state)
        self._db.update_batch_job_status(job_name, state)
        dest_file = getattr(getattr(job, "dest", None), "file_name", None)
        return state, dest_file

    def collect_job(self, job_name: str) -> BatchCollectSummary:
        """Check a job and, if succeeded, download results, validate, deduplicate, and save."""
        job = self._client.batches.get(name=job_name)
        state = str(job.state.name if hasattr(job.state, "name") else job.state)

        if state != "JOB_STATE_SUCCEEDED":
            is_terminal = state in COMPLETED_BATCH_STATES
            self._db.update_batch_job_status(job_name, state, collected=is_terminal)
            return BatchCollectSummary(
                job_name=job_name,
                status=state,
                accepted=0,
                rejected=0,
                duplicates=0,
                added_hours=0.0,
            )

        dest_file = getattr(getattr(job, "dest", None), "file_name", None)
        if not dest_file:
            raise RuntimeError(f"Batch job {job_name} succeeded without dest.file_name")

        safe_name = job_name.replace("/", "_")
        out_jsonl = self._batches_dir / f"{safe_name}_results.jsonl"
        with atomic_path(out_jsonl) as temp:
            self._client.files.download(file=dest_file, destination=str(temp))

        key_categories = self._db.get_batch_key_categories(job_name)
        model_name = str(getattr(job, "model", "") or "")
        if model_name.startswith("models/"):
            model_name = model_name.removeprefix("models/")

        total_acc = 0
        total_rej = 0
        total_dup = 0
        added_sec = 0.0

        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                line_obj = json.loads(line)
                key, raw_items, in_tok, out_tok, thought_tok, err = parse_batch_output_line(line_obj)
                expected_cat: Category | None = key_categories.get(key)
                if not key or expected_cat is None:
                    raise ValueError(f"Missing or unknown response key in {job_name}")

                if self._db.has_api_call(key):
                    continue

                ingest = ingest_batch_items(
                    self._db,
                    self._exporter,
                    batch_key=key,
                    mode="batch",
                    model=model_name,
                    category=expected_cat,
                    raw_items=raw_items,
                    batch_error=err,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    thought_tokens=thought_tok,
                    latency_ms=0.0,
                )
                total_acc += ingest.accepted
                total_rej += ingest.rejected
                total_dup += ingest.duplicates
                added_sec += ingest.added_sec

        if any(not self._db.has_api_call(key) for key in key_categories):
            raise ValueError(f"Incomplete result for {job_name}. Retry collection to resume.")
        self._db.update_batch_job_status(job_name, state, collected=True)
        return BatchCollectSummary(
            job_name=job_name,
            status=state,
            accepted=total_acc,
            rejected=total_rej,
            duplicates=total_dup,
            added_hours=round(added_sec / 3600.0, 4),
        )
