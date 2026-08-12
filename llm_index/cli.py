"""Command-line interface for llm-index."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from llm_index.cache import CacheHub
from llm_index.indexer import DocumentIndexer
from llm_index.ollama import OllamaClient, OllamaWarmer
from llm_index.profiles import get_profile, list_profiles
from llm_index.rag import RAGEngine

app = typer.Typer(
    name="llm-index",
    help="LLMIndexing with Ollama warming, caches, and model-aware presets.",
    add_completion=False,
    no_args_is_help=True,
)
cache_app = typer.Typer(help="Inspect / clear embedding + search caches.")
app.add_typer(cache_app, name="cache")
console = Console()

DEFAULT_CACHE = Path.home() / ".cache" / "llm-index"


@app.command("profiles")
def profiles_cmd() -> None:
    """List best-indexing presets for known Ollama models."""
    table = Table(title="Model indexing profiles")
    table.add_column("Model")
    table.add_column("Dim", justify="right")
    table.add_column("Bits", justify="right")
    table.add_column("Chunk", justify="right")
    table.add_column("Keep-alive")
    table.add_column("Notes")
    for p in list_profiles():
        table.add_row(
            p.name,
            str(p.dim) if p.dim else "—",
            str(p.bit_width) if p.dim else "—",
            f"{p.chunk_size}/{p.chunk_overlap}" if p.dim else "—",
            p.keep_alive,
            p.notes[:60],
        )
    console.print(table)


@app.command("warm")
def warm_cmd(
    embed_model: str | None = typer.Option(
        "nomic-embed-text", "--embed", "-e", help="Embedding model to warm"
    ),
    chat_model: str | None = typer.Option(
        None, "--chat", "-c", help="Chat/generate model to warm"
    ),
    all_models: bool = typer.Option(False, "--all", help="Warm every local Ollama model"),
    keep_alive: str = typer.Option("30m", "--keep-alive", "-k"),
    host: str = typer.Option("http://127.0.0.1:11434", "--host"),
) -> None:
    """Preload Ollama models into memory (eliminate cold-start latency)."""
    with OllamaClient(host=host) as client:
        if not client.is_alive():
            console.print("[red]Ollama is not reachable at[/red]", host)
            raise typer.Exit(1)
        warmer = OllamaWarmer(client)
        if all_models:
            results = warmer.warm_all_listed(keep_alive=keep_alive)
        else:
            results = warmer.warm(
                embed_model=embed_model,
                chat_model=chat_model,
                keep_alive=keep_alive,
            )
    for r in results:
        status = "[green]ok[/green]" if r.ok else "[red]fail[/red]"
        console.print(
            f"{status}  {r.kind:8}  {r.model}  {r.elapsed_ms:.0f}ms  "
            f"keep_alive={r.keep_alive}  {r.detail}"
        )
    if results and not all(r.ok for r in results):
        raise typer.Exit(1)


@app.command("index")
def index_cmd(
    path: Path = typer.Argument(..., help="File or directory to index"),
    out: Path = typer.Option(Path("./data/index"), "--out", "-o", help="Output index path"),
    embed_model: str = typer.Option("nomic-embed-text", "--embed", "-e"),
    bit_width: int | None = typer.Option(None, "--bits", help="Override bit width (2 or 4)"),
    keep_alive: str = typer.Option("30m", "--keep-alive", "-k"),
    no_warm: bool = typer.Option(False, "--no-warm", help="Skip Ollama preload"),
    cache_dir: Path = typer.Option(DEFAULT_CACHE, "--cache-dir", help="Embedding cache directory"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable embedding/answer disk caches"),
    rebuild: bool = typer.Option(
        False, "--rebuild", help="Re-embed even if chunk checksum already indexed"
    ),
    purge_missing: bool = typer.Option(
        False,
        "--purge-missing",
        help="Remove indexed sources that are no longer in the input path",
    ),
    host: str = typer.Option("http://127.0.0.1:11434", "--host"),
) -> None:
    """Chunk, embed via Ollama (cached), and build an LLMIndexing index."""
    # Append into existing index when present (enables incremental skip).
    existing = None
    if out.is_dir() or not out.suffix:
        candidates = [out / "index.lli", out / "index.tvim"]
        meta = out / "index.meta.json"
    else:
        candidates = [out.with_suffix(".lli"), out.with_suffix(".tvim")]
        meta = out.with_suffix(".meta.json")
    idx_file = next((p for p in candidates if p.exists()), candidates[0])
    if not rebuild and idx_file.exists() and meta.exists():
        from llm_index.index import LLMIndexing

        existing = LLMIndexing.load(out)

    caches: CacheHub | bool = CacheHub.disabled() if no_cache else CacheHub.default(cache_dir)
    with DocumentIndexer(
        embed_model=embed_model,
        host=host,
        bit_width=bit_width,
        warm=not no_warm,
        keep_alive=keep_alive,
        caches=caches,  # type: ignore[arg-type]
        skip_unchanged=not rebuild,
        purge_missing=purge_missing,
        index=existing,
    ) as indexer:
        if path.is_dir():
            stats = indexer.index_directory(path)
        else:
            stats = indexer.index_files([path])
        saved = indexer.save(out)
        stats.path = str(saved)

    console.print(
        f"[green]Indexed[/green] files={stats.files} chunks={stats.chunks} "
        f"vectors={stats.vectors} skipped={stats.skipped_unchanged} "
        f"removed_stale={stats.removed_stale} "
        f"embed_hits={stats.embed_hits} embed_misses={stats.embed_misses} "
        f"dim={stats.dim} bits={stats.bit_width} warmed={stats.warmed}"
    )
    console.print(f"Wrote {saved}")


@app.command("search")
def search_cmd(
    index_path: Path = typer.Argument(..., help="Path to saved index"),
    query: str = typer.Argument(..., help="Search query"),
    k: int = typer.Option(5, "--k", "-k"),
    embed_model: str | None = typer.Option(None, "--embed", "-e"),
    keep_alive: str = typer.Option("30m", "--keep-alive"),
    cache_dir: Path = typer.Option(DEFAULT_CACHE, "--cache-dir"),
    host: str = typer.Option("http://127.0.0.1:11434", "--host"),
) -> None:
    """Semantic search against a saved LLMIndexing index (cached embeds + results)."""
    with RAGEngine.load(
        index_path,
        embed_model=embed_model,
        host=host,
        keep_alive=keep_alive,
        warm=True,
        cache_dir=cache_dir,
    ) as engine:
        hits = engine.retrieve(query, k=k)
        stats = engine.caches.stats() if engine.caches else {}

    if not hits:
        console.print("[yellow]No hits[/yellow]")
        return
    for i, hit in enumerate(hits, start=1):
        console.print(
            f"[bold]{i}.[/bold] id={hit.id} score={hit.score:.4f} source={hit.source}"
        )
        preview = hit.text.replace("\n", " ")
        if len(preview) > 200:
            preview = preview[:197] + "..."
        console.print(f"   {preview}")
    if stats:
        emb = stats.get("embedding", {})
        sea = stats.get("search", {})
        console.print(
            f"[dim]cache embed_hit_rate={emb.get('hit_rate', 0):.2f} "
            f"search_hit_rate={sea.get('hit_rate', 0):.2f}[/dim]"
        )


@app.command("ask")
def ask_cmd(
    index_path: Path = typer.Argument(..., help="Path to saved index"),
    query: str = typer.Argument(..., help="Question"),
    k: int = typer.Option(3, "--k"),
    embed_model: str | None = typer.Option(None, "--embed", "-e"),
    chat_model: str = typer.Option("llama3.2:3b", "--chat", "-c"),
    keep_alive: str = typer.Option("30m", "--keep-alive"),
    mode: str = typer.Option(
        "fast",
        "--mode",
        "-m",
        help="fast=<500ms extractive (default) | generate=LLM (may exceed budget)",
    ),
    budget_ms: int = typer.Option(500, "--budget-ms", help="Latency budget in milliseconds"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable embedding/answer disk caches"),
    cache_dir: Path = typer.Option(DEFAULT_CACHE, "--cache-dir"),
    host: str = typer.Option("http://127.0.0.1:11434", "--host"),
) -> None:
    """Answer a question. Default mode is fast (<500ms extractive)."""
    if mode not in ("fast", "generate"):
        console.print("[red]mode must be 'fast' or 'generate'[/red]")
        raise typer.Exit(2)
    caches: CacheHub | bool = CacheHub.disabled() if no_cache else CacheHub.default(cache_dir)
    with RAGEngine.load(
        index_path,
        embed_model=embed_model,
        chat_model=chat_model,
        host=host,
        keep_alive=keep_alive,
        warm=True,
        caches=caches,  # type: ignore[arg-type]
        mode=mode,  # type: ignore[arg-type]
        budget_ms=budget_ms,
    ) as engine:
        result = engine.ask(query, k=k, mode=mode, budget_ms=budget_ms)  # type: ignore[arg-type]

    tone = "green" if result.within_budget else "yellow"
    console.print(
        f"[dim]mode={result.mode} latency={result.latency_ms:.0f}ms "
        f"budget={budget_ms}ms within_budget={result.within_budget} "
        f"answer_cached={result.cache_hit} embed_cached={result.embed_from_cache}[/dim]"
    )
    console.print(f"[{tone}]{result.answer}[/{tone}]")
    console.print()
    console.print("[dim]Sources:[/dim]")
    for hit in result.hits:
        console.print(f"  • {hit.source} (score={hit.score:.4f})")


@app.command("probe")
def probe_cmd(
    model: str = typer.Argument(..., help="Ollama embedding model name"),
    host: str = typer.Option("http://127.0.0.1:11434", "--host"),
) -> None:
    """Probe embedding dimension and show the resolved indexing profile."""
    profile = get_profile(model)
    with OllamaClient(host=host) as client:
        if not client.is_alive():
            console.print("[red]Ollama is not reachable[/red]")
            raise typer.Exit(1)
        dim = client.probe_embedding_dim(model, keep_alive=profile.keep_alive)
    resolved = get_profile(model, dim=dim)
    console.print(f"model={resolved.name}")
    console.print(f"dim={resolved.dim}  bits={resolved.bit_width}")
    console.print(
        f"chunk={resolved.chunk_size}/{resolved.chunk_overlap}  "
        f"batch={resolved.embed_batch_size}  keep_alive={resolved.keep_alive}"
    )
    if resolved.notes:
        console.print(f"notes={resolved.notes}")


@cache_app.command("stats")
def cache_stats_cmd(
    cache_dir: Path = typer.Option(DEFAULT_CACHE, "--cache-dir"),
) -> None:
    """Show embedding / search cache statistics."""
    hub = CacheHub.default(cache_dir)
    # Load persisted stats if present.
    stats_path = cache_dir / "stats.json"
    if stats_path.exists():
        import json

        data = json.loads(stats_path.read_text(encoding="utf-8"))
    else:
        data = hub.stats()
    console.print(data)


@cache_app.command("clear")
def cache_clear_cmd(
    cache_dir: Path = typer.Option(DEFAULT_CACHE, "--cache-dir"),
    disk: bool = typer.Option(True, "--disk/--memory-only", help="Also delete on-disk .npy files"),
) -> None:
    """Clear embedding and search caches."""
    hub = CacheHub.default(cache_dir)
    hub.clear(disk=disk)
    console.print(f"[green]Cleared[/green] cache at {cache_dir} (disk={disk})")


if __name__ == "__main__":
    app()
