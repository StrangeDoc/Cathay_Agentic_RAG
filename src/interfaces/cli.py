"""Command-line interface for the Agentic RAG Chatbot.

Provides an interactive REPL for asking questions about the
travel insurance policy.
"""

from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.agent import AgentPlanner, AgentTools, ConversationMemory
from src.config import get_settings
from src.ingestion import InsuranceDocumentChunker
from src.llm import get_llm_provider
from src.retrieval import HybridRetriever
from src.utils import setup_logging

app = typer.Typer(help="Agentic RAG Chatbot CLI")
console = Console()


def _ensure_indexed(settings) -> HybridRetriever:
    """Ensure documents are indexed, indexing if needed."""
    llm = get_llm_provider(settings)

    # Check if vector store exists
    vector_dir = settings.vector_store_dir
    if vector_dir.exists() and any(vector_dir.iterdir()):
        console.print("[dim]Loading existing index...[/dim]")
        retriever = HybridRetriever(llm_provider=llm, settings=settings)
        # Try to load BM25 index
        if settings.bm25_index_path.exists():
            retriever.load_bm25_index()
        return retriever

    # Need to index
    console.print("[yellow]Index not found. Running initial indexing...[/yellow]")
    return _run_indexing(settings, llm)


def _run_indexing(settings, llm) -> HybridRetriever:
    """Run document indexing."""
    # Parse and chunk document
    console.print(f"[dim]Parsing: {settings.pdf_path}[/dim]")
    chunker = InsuranceDocumentChunker(settings.pdf_path)
    chunks = chunker.chunk_from_pdf()
    console.print(f"[green]Extracted {len(chunks)} chunks[/green]")

    # Create retriever and index
    console.print("[dim]Building index...[/dim]")
    retriever = HybridRetriever(llm_provider=llm, chunks=chunks, settings=settings)
    retriever.save_bm25_index()
    console.print("[green]Indexing complete![/green]")

    return retriever


@app.command()
def ingest(
    pdf_path: Path = typer.Option(
        None, "--pdf", "-p", help="Path to PDF (defaults to configured path)"
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Force re-indexing"
    ),
) -> None:
    """Index the insurance policy document."""
    setup_logging("INFO")
    settings = get_settings()

    if pdf_path:
        settings.data_dir = pdf_path.parent
        # Update pdf path in settings
        import os
        os.environ["DATA_DIR"] = str(pdf_path.parent)

    if force:
        # Clear existing index
        if settings.vector_store_dir.exists():
            import shutil
            shutil.rmtree(settings.vector_store_dir)
        if settings.bm25_index_path.exists():
            settings.bm25_index_path.unlink()

    llm = get_llm_provider(settings)
    _run_indexing(settings, llm)


@app.command()
def chat(
    show_trace: bool = typer.Option(
        False, "--trace", "-t", help="Show agent execution trace"
    ),
    mock: bool = typer.Option(
        False, "--mock", "-m", help="Use mock LLM (no API calls)"
    ),
) -> None:
    """Start interactive chat session."""
    setup_logging("WARNING")  # Reduce noise in chat mode
    settings = get_settings()

    if mock:
        settings.use_mock_llm = True

    console.print(
        Panel(
            "[bold]旅遊不便險條款問答助理[/bold]\n\n"
            "輸入問題開始對話，輸入 [bold cyan]quit[/bold cyan] 或 [bold cyan]exit[/bold cyan] 離開\n"
            "輸入 [bold cyan]clear[/bold cyan] 清除對話歷史\n"
            "輸入 [bold cyan]trace[/bold cyan] 切換執行軌跡顯示",
            title="歡迎",
            border_style="blue",
        )
    )

    # Initialize components
    try:
        retriever = _ensure_indexed(settings)
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        console.print(
            "[yellow]Tip: Copy .env.example to .env and configure your API keys[/yellow]"
        )
        raise typer.Exit(1)

    llm = get_llm_provider(settings)
    tools = AgentTools(retriever)
    memory = ConversationMemory()
    agent = AgentPlanner(llm, tools, memory, settings)

    while True:
        try:
            question = console.input("\n[bold cyan]您的問題:[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]再見！[/dim]")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            console.print("[dim]再見！[/dim]")
            break

        if question.lower() == "clear":
            agent.reset_memory()
            console.print("[dim]對話歷史已清除[/dim]")
            continue

        if question.lower() == "trace":
            show_trace = not show_trace
            status = "開啟" if show_trace else "關閉"
            console.print(f"[dim]執行軌跡顯示已{status}[/dim]")
            continue

        # Run agent
        with console.status("[bold green]思考中..."):
            response = agent.run(question)

        # Display answer
        console.print()
        console.print(Panel(Markdown(response.answer), title="回答", border_style="green"))

        # Display citations
        if response.citations:
            console.print(
                f"[dim]📄 來源: {', '.join(response.citations[:5])}[/dim]"
            )

        # Display trace if enabled
        if show_trace:
            _display_trace(response.trace)


def _display_trace(trace) -> None:
    """Display agent execution trace."""
    table = Table(title="執行軌跡", show_header=True, header_style="bold magenta")
    table.add_column("步驟", style="cyan", width=12)
    table.add_column("內容", style="dim")

    for i, step in enumerate(trace.steps, 1):
        step_type_map = {
            "think": "🤔 思考",
            "tool_call": "🔧 工具",
            "observe": "👀 觀察",
            "answer": "💬 回答",
        }
        step_label = step_type_map.get(step.step_type, step.step_type)

        content = step.content[:100] + "..." if len(step.content) > 100 else step.content
        if step.tool_name:
            content = f"[{step.tool_name}] {content}"

        table.add_row(step_label, content)

    console.print(table)
    console.print(f"[dim]迭代次數: {trace.iterations}, 檢索條款: {len(trace.retrieved_chunks)}[/dim]")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask"),
    show_trace: bool = typer.Option(False, "--trace", "-t", help="Show trace"),
    mock: bool = typer.Option(False, "--mock", "-m", help="Use mock LLM"),
) -> None:
    """Ask a single question (non-interactive)."""
    setup_logging("WARNING")
    settings = get_settings()

    if mock:
        settings.use_mock_llm = True

    retriever = _ensure_indexed(settings)
    llm = get_llm_provider(settings)
    tools = AgentTools(retriever)
    agent = AgentPlanner(llm, tools, settings=settings)

    response = agent.run(question)

    console.print(Panel(Markdown(response.answer), title="回答", border_style="green"))

    if response.citations:
        console.print(f"[dim]📄 來源: {', '.join(response.citations)}[/dim]")

    if show_trace:
        _display_trace(response.trace)


def main() -> None:
    """Entry point."""
    app()


if __name__ == "__main__":
    main()
