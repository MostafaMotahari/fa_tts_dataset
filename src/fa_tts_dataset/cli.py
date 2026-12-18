"""Typer CLI entrypoints for Persian 500h TTS dataset generation, benchmarking, and QA."""

import asyncio
import json
import logging
import signal
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from fa_tts_dataset.config import (
    CATEGORY_SPECS,
    SCALE_PRESETS,
    AppSettings,
    ExecutionMode,
    ScalePresetName,
    ThinkingLevel,
    compute_category_hour_targets,
)
from fa_tts_dataset.gemini.batch_api import BatchJobManager
from fa_tts_dataset.gemini.client import GeminiInteractionsClient, build_genai_client, build_interactions_client
from fa_tts_dataset.pipeline import (
    build_pending_batch_specs,
    run_interactive_generation,
    run_model_benchmark,
)
from fa_tts_dataset.prompts.seeds import SeedPlanner
from fa_tts_dataset.schemas import VALID_CATEGORIES, Category
from fa_tts_dataset.storage.exporter import DatasetExporter, write_stats_report
from fa_tts_dataset.storage.state_db import StateDB
from fa_tts_dataset.validation.phonemes import ALLOWED_PHONEMES
from fa_tts_dataset.validation.validator import validate_utterance

app = typer.Typer(
    name="fa-tts",
    help="Persian 500h TTS Dataset Generator, Validator & Quota Tracker (Gemini API).",
    no_args_is_help=True,
)
console = Console()


def _resolve_hours(preset: ScalePresetName, hours: float | None) -> float:
    return hours if hours is not None else SCALE_PRESETS[preset]


def _resolve_run_dir(settings: AppSettings, run_name: str) -> Path:
    return settings.output_dir / run_name


def _parse_category_models(entries: list[str]) -> dict[Category, str]:
    mapping: dict[Category, str] = {}
    for entry in entries:
        if "=" not in entry:
            raise typer.BadParameter(f"Expected category=model, got '{entry}'")
        cat, model = entry.split("=", 1)
        if cat not in VALID_CATEGORIES:
            raise typer.BadParameter(f"Unknown category '{cat}'. Valid: {', '.join(VALID_CATEGORIES)}")
        mapping[cat] = model.strip()  # type: ignore[index]
    return mapping


def _render_stats_table(stats: dict, target_hours: float | None = None) -> None:
    targets = compute_category_hour_targets(target_hours) if target_hours else None
    table = Table(title="Dataset Progress by Category")
    table.add_column("Category", style="cyan")
    table.add_column("Bucket", style="white")
    table.add_column("Rows", justify="right")
    table.add_column("Hours", justify="right")
    if targets:
        table.add_column("Target (h)", justify="right")
        table.add_column("Done %", justify="right")
    table.add_column("Words", justify="right")

    for cat in VALID_CATEGORIES:
        c_stats = stats["categories"][cat]
        hours_val = float(c_stats["hours"])
        row_cells = [
            cat,
            CATEGORY_SPECS[cat].bucket_label,
            f"{c_stats['rows']:,}",
            f"{hours_val:.2f}",
        ]
        if targets:
            tgt = targets[cat]
            pct = (hours_val / tgt * 100.0) if tgt > 0 else 100.0
            row_cells.extend([f"{tgt:.2f}", f"{pct:.1f}%"])
        row_cells.append(f"{c_stats['word_count']:,}")
        table.add_row(*row_cells)

    total_h = float(stats["total_hours"])
    footer = ["TOTAL", "", f"{stats['total_rows']:,}", f"{total_h:.2f}"]
    if targets and target_hours:
        footer.extend([f"{target_hours:.2f}", f"{(total_h / target_hours * 100.0):.1f}%"])
    footer.append(f"{stats['total_words']:,}")
    table.add_section()
    table.add_row(*footer, style="bold green")
    console.print(table)

    api = stats["api"]
    console.print(
        f"[bold]API Calls:[/bold] {api['calls']:,} | "
        f"[bold]Pass Rate:[/bold] {api['pass_rate'] * 100:.1f}% | "
        f"[bold]Tokens (in/out/thought):[/bold] "
        f"{api['input_tokens']:,} / {api['output_tokens']:,} / {api['thought_tokens']:,} | "
        f"[bold]Est. Cost:[/bold] ${api['cost_usd']:.4f}"
    )

    top_api = stats.get("top_api_errors") or []
    top_rej = stats.get("top_rejection_errors") or []
    if top_api or top_rej:
        err_table = Table(title="Most Occurred Errors (API & Validation)")
        err_table.add_column("Source", style="yellow")
        err_table.add_column("Count", justify="right", style="red")
        err_table.add_column("Error / Reason", style="white")
        for entry in top_api[:8]:
            err_table.add_row("API", f"{entry['count']:,}", entry["error"])
        for entry in top_rej[:8]:
            sample = entry.get("sample") or entry["error"]
            err_table.add_row("Validation", f"{entry['count']:,}", sample)
        console.print(err_table)

    recent_api = stats.get("recent_api_errors") or []
    if recent_api:
        console.print("[bold yellow]Recent API errors:[/bold yellow]")
        for item in recent_api[:5]:
            console.print(
                f"  - [{item['created_at']}] {item['batch_key']} ({item['model']}): {item['error_message']}"
            )


@contextmanager
def _run_log_context(run_dir: Path) -> Iterator[Path]:
    """Attach a run-scoped file logger and console warning handler."""
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    pkg_logger = logging.getLogger("fa_tts_dataset")
    prev_level = pkg_logger.level
    pkg_logger.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(fmt)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.WARNING)
    stream_handler.setFormatter(fmt)

    pkg_logger.addHandler(file_handler)
    pkg_logger.addHandler(stream_handler)
    try:
        yield log_path
    finally:
        pkg_logger.removeHandler(file_handler)
        pkg_logger.removeHandler(stream_handler)
        file_handler.close()
        stream_handler.close()
        pkg_logger.setLevel(prev_level)


def _open_writer(run_dir: Path, restore_from: Path | None = None) -> StateDB:
    try:
        return StateDB(run_dir / "state.db", restore_from=restore_from)
    except (RuntimeError, ValueError, sqlite3.DatabaseError) as exc:
        raise typer.BadParameter(str(exc)) from None


async def _generate_until_stopped(*args, **kwargs):
    """Handle terminal interrupts and Docker stop without interrupting a SQLite commit."""
    if threading.current_thread() is not threading.main_thread():
        return await run_interactive_generation(*args, **kwargs)
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    received = None

    def request_stop(signum: int) -> None:
        nonlocal received
        if received is None:
            received = signum
            console.print("Stopping generation. Waiting up to five seconds for pending requests.")
            stop.set()

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        for sig in previous:
            loop.add_signal_handler(sig, request_stop, sig)
        stats = await run_interactive_generation(*args, stop_requested=stop, **kwargs)
    finally:
        for sig, handler in previous.items():
            loop.remove_signal_handler(sig)
            signal.signal(sig, handler)
    if received is not None:
        raise typer.Exit(code=128 + received)
    return stats


@app.command()
def generate(
    run_name: Annotated[str, typer.Option(help="Run directory name under output/")] = "fa_tts_500h",
    preset: Annotated[ScalePresetName, typer.Option(help="Scale preset: pilot (1h), studio (80h), scale (500h)")] = "scale",
    hours: Annotated[float | None, typer.Option(help="Override target hours directly")] = None,
    model: Annotated[str | None, typer.Option(help="Default provider model ID")] = None,
    category_model: Annotated[
        list[str] | None,
        typer.Option(help="Per-category override e.g. g2p_trap=gemini-4-hydrogen"),
    ] = None,
    mode: Annotated[ExecutionMode, typer.Option(help="Interactions API tier: flex (50% off) or standard")] = "flex",
    thinking_level: Annotated[ThinkingLevel | None, typer.Option(help="Thinking level: minimal, low, medium, high")] = None,
    batch_size: Annotated[int | None, typer.Option(min=1, help="Utterances requested per API call")] = None,
    concurrency: Annotated[int | None, typer.Option(min=1, help="Maximum simultaneous requests")] = None,
    requests_per_minute: Annotated[
        int | None, typer.Option(min=1, help="Pace request starts across all workers, including application retries")
    ] = None,
    max_calls: Annotated[int | None, typer.Option(min=0, help="Maximum prompt batches, excluding retries")] = None,
    continue_on_all_errors: Annotated[
        bool | None,
        typer.Option(
            "--retry-all-errors/--no-retry-all-errors",
            help="Also wait and retry non-transient errors (e.g., temporary 401/403 key expiry) until resolved",
        ),
    ] = None,
    fail_on_transient_errors: Annotated[
        bool,
        typer.Option(
            "--fail-on-transient-errors",
            help="Stop immediately if a batch fails all retries instead of backing off and continuing",
        ),
    ] = False,
    seed: Annotated[int, typer.Option(help="Base RNG seed for deterministic prompt sampling")] = 2026,
) -> None:
    """Generate and validate Persian TTS utterances via the Interactions API (Flex or Standard)."""
    load_dotenv()
    settings = AppSettings()
    if mode == "batch":
        raise typer.BadParameter("Use 'fa-tts batch-submit' and 'fa-tts batch-collect' for async Batch API.")

    target_hours = _resolve_hours(preset, hours)
    resolved_model = model or settings.model
    resolved_thinking = thinking_level or settings.thinking_level
    resolved_batch = batch_size or settings.batch_size
    resolved_conc = concurrency or settings.concurrency
    resolved_rpm = requests_per_minute or settings.requests_per_minute
    resolved_retry_all = (
        settings.continue_on_all_errors if continue_on_all_errors is None else continue_on_all_errors
    )
    cat_overrides = _parse_category_models(category_model or [])

    run_dir = _resolve_run_dir(settings, run_name)
    exporter = DatasetExporter(run_dir)
    interactions_client = GeminiInteractionsClient(
        build_interactions_client(settings), max_retries=settings.max_retries, requests_per_minute=resolved_rpm
    )

    console.print(
        f"[bold cyan]Starting generation[/bold cyan] run=[green]{run_name}[/green] "
        f"target=[yellow]{target_hours}h[/yellow] model=[magenta]{resolved_model}[/magenta] "
        f"mode=[blue]{mode}[/blue] thinking={resolved_thinking} concurrency={resolved_conc}"
        + (f" requests/min={resolved_rpm}" if resolved_rpm else "")
    )

    db = _open_writer(run_dir)
    try:
        with _run_log_context(run_dir) as log_path:
            console.print(f"Logging detailed errors and batch events to [green]{log_path}[/green]")
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed:.2f}/{task.total:.2f} h"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                task = progress.add_task("Generating audio text corpus", total=target_hours)
                done_sec = sum(c["duration_sec"] for c in db.get_progress_by_category().values())
                progress.update(task, completed=min(target_hours, done_sec / 3600))

                def _on_batch(spec, ingest) -> None:
                    nonlocal done_sec
                    done_sec += ingest.added_sec
                    progress.update(
                        task,
                        completed=min(target_hours, done_sec / 3600),
                        description=f"Last: {spec.batch_key} (+{ingest.accepted} rows, {ingest.rejected} rej)",
                    )

                def _on_batch_error(spec, exc: Exception, consecutive: int, delay: float) -> None:
                    console.print(
                        f"[yellow]Error on {spec.batch_key} ({exc}); "
                        f"consecutive={consecutive}, backing off {delay:.0f}s and continuing...[/yellow]"
                    )
                    progress.update(
                        task,
                        description=f"Waiting {delay:.0f}s after error on {spec.batch_key} ({exc})",
                    )

                stats = asyncio.run(
                    _generate_until_stopped(
                        interactions_client,
                        db,
                        exporter,
                        run_dir=run_dir,
                        total_hours=target_hours,
                        default_model=resolved_model,
                        mode=mode,
                        thinking_level=resolved_thinking,
                        batch_size=resolved_batch,
                        concurrency=resolved_conc,
                        seed=seed,
                        category_models=cat_overrides,
                        max_calls=max_calls,
                        continue_on_transient_errors=not fail_on_transient_errors,
                        continue_on_all_errors=resolved_retry_all,
                        on_batch_done=_on_batch,
                        on_batch_error=_on_batch_error,
                    )
                )
            _render_stats_table(stats, target_hours=target_hours)
    finally:
        db.close()


@app.command("batch-submit")
def batch_submit(
    run_name: Annotated[str, typer.Option(help="Run directory name under output/")] = "fa_tts_500h",
    preset: Annotated[ScalePresetName, typer.Option(help="Scale preset: pilot, studio, scale")] = "scale",
    hours: Annotated[float | None, typer.Option(help="Override target hours")] = None,
    model: Annotated[str | None, typer.Option(help="Gemini model ID")] = None,
    thinking_level: Annotated[ThinkingLevel | None, typer.Option(help="Thinking level")] = None,
    batch_size: Annotated[int | None, typer.Option(help="Utterances per prompt request")] = None,
    chunk_requests: Annotated[int, typer.Option(help="Max prompt requests per Batch API JSONL job")] = 1000,
    max_requests: Annotated[int | None, typer.Option(help="Optional cap on total requests to submit")] = None,
    seed: Annotated[int, typer.Option(help="Base RNG seed")] = 2026,
) -> None:
    """Build JSONL batch jobs and submit them to the asynchronous 50%-discounted Gemini Batch API."""
    load_dotenv()
    settings = AppSettings()
    target_hours = _resolve_hours(preset, hours)
    resolved_model = model or settings.model
    resolved_thinking = thinking_level or settings.thinking_level
    resolved_batch = batch_size or settings.batch_size

    run_dir = _resolve_run_dir(settings, run_name)
    exporter = DatasetExporter(run_dir)
    genai_client = build_genai_client(settings.gemini_api_key, timeout_seconds=settings.timeout_seconds)
    db = _open_writer(run_dir)
    planner = SeedPlanner(base_seed=seed)

    try:
        manager = BatchJobManager(genai_client, run_dir, db, exporter)
        specs = build_pending_batch_specs(
            db,
            planner,
            total_hours=target_hours,
            batch_size=resolved_batch,
            overfill_factor=1.08,
            max_batches=max_requests,
        )
        if not specs:
            console.print("[green]All categories have already reached their target hours.[/green]")
            return

        console.print(
            f"Submitting [bold]{len(specs)}[/bold] prompt requests across "
            f"[bold]{(len(specs) + chunk_requests - 1) // chunk_requests}[/bold] Batch API job(s)..."
        )
        for start in range(0, len(specs), chunk_requests):
            chunk = specs[start : start + chunk_requests]
            display = f"{run_name}_chunk_{start // chunk_requests:04d}"
            job_name = manager.submit_specs(
                chunk,
                model=resolved_model,
                display_name=display,
                thinking_level=resolved_thinking,
            )
            console.print(f"Submitted job [cyan]{job_name}[/cyan] ({len(chunk)} requests)")
    finally:
        db.close()


@app.command("batch-collect")
def batch_collect(
    run_name: Annotated[str, typer.Option(help="Run directory name under output/")] = "fa_tts_500h",
    preset: Annotated[ScalePresetName, typer.Option(help="Scale preset for target display")] = "scale",
    hours: Annotated[float | None, typer.Option(help="Override target hours for progress display")] = None,
) -> None:
    """Poll pending Batch API jobs, validate completed results, and merge into the dataset."""
    load_dotenv()
    settings = AppSettings()
    target_hours = _resolve_hours(preset, hours)
    run_dir = _resolve_run_dir(settings, run_name)
    exporter = DatasetExporter(run_dir)
    genai_client = build_genai_client(settings.gemini_api_key, timeout_seconds=settings.timeout_seconds)
    db = _open_writer(run_dir)

    try:
        manager = BatchJobManager(genai_client, run_dir, db, exporter)
        pending = db.list_pending_batch_jobs()
        if not pending:
            console.print("[yellow]No uncollected batch jobs found.[/yellow]")
        for job in pending:
            summary = manager.collect_job(job["job_name"])
            console.print(
                f"Job [cyan]{summary.job_name}[/cyan] -> [bold]{summary.status}[/bold] "
                f"(+{summary.accepted} rows, {summary.rejected} rej, {summary.duplicates} dup, +{summary.added_hours:.2f}h)"
            )
        stats = db.get_summary_stats()
        write_stats_report(run_dir, stats)
        if pending:
            db.maybe_backup(force=True)
        _render_stats_table(stats, target_hours=target_hours)
    finally:
        db.close()


@app.command()
def benchmark(
    hours: Annotated[float, typer.Option(help="Pilot audio hours per model (default 0.25h = 15m)")] = 0.25,
    models: Annotated[str | None, typer.Option(help="Comma-separated model IDs")] = None,
    mode: Annotated[ExecutionMode, typer.Option(help="flex or standard")] = "flex",
    thinking_level: Annotated[ThinkingLevel | None, typer.Option(help="Thinking level")] = None,
    batch_size: Annotated[int, typer.Option(help="Utterances per API call")] = 25,
    concurrency: Annotated[int, typer.Option(min=1, help="Concurrent calls")] = 6,
    seed: Annotated[int, typer.Option(help="Shared benchmark seed")] = 9999,
) -> None:
    """Run an apples-to-apples pilot benchmark comparing Gemini models on accuracy and projected 500h cost."""
    load_dotenv()
    settings = AppSettings()
    if models is None:
        models = settings.model if settings.proxy_url else f"{settings.model},{settings.benchmark_model}"
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    resolved_thinking = thinking_level or settings.thinking_level
    genai_client = build_interactions_client(settings)
    interactions_client = GeminiInteractionsClient(
        genai_client, max_retries=settings.max_retries, requests_per_minute=settings.requests_per_minute
    )

    console.print(
        f"[bold cyan]Benchmarking[/bold cyan] models={model_list} "
        f"hours={hours} mode={mode} thinking={resolved_thinking}"
    )

    with _run_log_context(settings.output_dir):
        summary = asyncio.run(
            run_model_benchmark(
                interactions_client,
                output_root=settings.output_dir,
                models=model_list,
                benchmark_hours=hours,
                mode=mode,
                thinking_level=resolved_thinking,
                batch_size=batch_size,
                concurrency=concurrency,
                seed=seed,
            )
        )

    table = Table(title="Model Benchmark Comparison")
    table.add_column("Model", style="magenta")
    table.add_column("Accepted", justify="right")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Hours", justify="right")
    table.add_column("Avg Latency", justify="right")
    table.add_column("Pilot Cost", justify="right")
    table.add_column("Proj. 80h", justify="right")
    table.add_column("Proj. 500h", justify="right")

    for m_name, rep in summary["models"].items():
        st = rep["stats"]
        api = st["api"]
        p80 = f"${rep['projected_80h_usd']:.2f}" if rep["projected_80h_usd"] is not None else "N/A"
        p500 = f"${rep['projected_500h_usd']:.2f}" if rep["projected_500h_usd"] is not None else "N/A"
        table.add_row(
            m_name,
            f"{st['total_rows']:,}",
            f"{api['pass_rate'] * 100:.1f}%",
            f"{st['total_hours']:.3f}",
            f"{rep['avg_latency_ms']:.0f} ms",
            f"${api['cost_usd']:.4f}",
            p80,
            p500,
        )
    console.print(table)
    for m_name, rep in summary["models"].items():
        if rep.get("top_errors"):
            console.print(f"[yellow]Top errors for {m_name}:[/yellow] {rep['top_errors'][:5]}")
    console.print(f"Saved report to [green]{summary['benchmark_dir']}/summary.json[/green] and [green]samples.md[/green]")


@app.command()
def validate(
    jsonl_path: Annotated[Path, typer.Argument(help="Path to JSONL file to validate offline")],
) -> None:
    """Validate an existing JSONL dataset file against all Persian linguistic and G2P rules."""
    if not jsonl_path.exists():
        raise typer.BadParameter(f"File not found: {jsonl_path}")

    total = 0
    valid = 0
    total_sec = 0.0
    err_counter: Counter[str] = Counter()
    phoneme_counts: Counter[str] = Counter()

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            obj = json.loads(line)
            res = validate_utterance(obj)
            if res.is_valid and res.row is not None:
                valid += 1
                total_sec += res.row.duration_sec
                for tok in res.row.phonemes.split():
                    if tok in ALLOWED_PHONEMES:
                        phoneme_counts[tok] += 1
            else:
                for err in res.errors:
                    err_counter[err.split(":")[0]] += 1

    missing_phonemes = sorted(ALLOWED_PHONEMES - set(phoneme_counts.keys()))
    pass_pct = (valid / total * 100.0) if total else 0.0
    console.print(
        f"[bold]Validated:[/bold] {valid:,}/{total:,} valid ({pass_pct:.1f}%) | "
        f"[bold]Total Audio Estimate:[/bold] {total_sec / 3600.0:.2f} h"
    )
    if err_counter:
        console.print("[yellow]Top validation errors:[/yellow]", dict(err_counter.most_common(10)))
    if missing_phonemes:
        console.print("[red]Missing phonemes from 29-phoneme inventory:[/red]", missing_phonemes)
    else:
        console.print("[green]All 29 Persian phonemes are covered.[/green]")


@app.command()
def stats(
    run_name: Annotated[str, typer.Option(help="Run directory name under output/")] = "fa_tts_500h",
    preset: Annotated[ScalePresetName, typer.Option(help="Scale preset for target display")] = "scale",
    hours: Annotated[float | None, typer.Option(help="Override target hours")] = None,
) -> None:
    """Display progress, phoneme coverage, and token cost for an existing generation run."""
    settings = AppSettings()
    run_dir = _resolve_run_dir(settings, run_name)
    db_path = run_dir / "state.db"
    if not db_path.exists():
        raise typer.BadParameter(f"No state.db found at {db_path}")

    db = StateDB(db_path, read_only=True)
    try:
        st = db.get_summary_stats()
        _render_stats_table(st, target_hours=_resolve_hours(preset, hours))
        rare = db.get_underrepresented_phonemes(limit=6)
        console.print(f"[bold]Lowest-frequency phonemes:[/bold] {' '.join(rare)}")
    finally:
        db.close()


@app.command()
def recover(
    run_name: Annotated[str, typer.Option(help="Existing run, or a new name when restoring a snapshot")],
    from_backup: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="Restore a verified snapshot into a new run")
    ] = None,
) -> None:
    """Rebuild dataset, shards, quarantine and stats offline from SQLite."""
    run_dir = _resolve_run_dir(AppSettings(), run_name)
    if from_backup is None and not (run_dir / "state.db").is_file():
        raise typer.BadParameter("No state.db found for that run")
    with closing(_open_writer(run_dir, from_backup)) as db:
        stats = db.get_summary_stats()
        write_stats_report(run_dir, stats)
        console.print(f"Rebuilt {stats['total_rows']:,} accepted rows in {run_dir}")


@app.command()
def backup(run_name: Annotated[str, typer.Option(help="Existing run name")]) -> None:
    """Save a verified snapshot, including committed changes in the WAL."""
    db_path = _resolve_run_dir(AppSettings(), run_name) / "state.db"
    if not db_path.is_file():
        raise typer.BadParameter("No state.db found for that run")
    try:
        with closing(StateDB(db_path, read_only=True)) as db:
            console.print(f"Backup saved to {db.backup()}")
    except (ValueError, sqlite3.DatabaseError) as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command()
def export(
    run_name: Annotated[str, typer.Option(help="Run directory name under output/")] = "fa_tts_500h",
    train_ratio: Annotated[float, typer.Option(help="Train split ratio")] = 0.98,
    val_ratio: Annotated[float, typer.Option(help="Validation split ratio")] = 0.01,
    test_ratio: Annotated[float, typer.Option(help="Test split ratio")] = 0.01,
    seed: Annotated[int, typer.Option(help="Shuffle seed")] = 42,
) -> None:
    """Export stratified train/val/test JSONL splits and manifest.json."""
    settings = AppSettings()
    run_dir = _resolve_run_dir(settings, run_name)
    exporter = DatasetExporter(run_dir)
    # A writer open regenerates the source JSONL and keeps it stable through the split.
    with closing(_open_writer(run_dir)) if (run_dir / "state.db").exists() else nullcontext():
        manifest = exporter.export_stratified_splits(
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
    console.print("[green]Export complete:[/green]")
    console.print_json(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    app()
