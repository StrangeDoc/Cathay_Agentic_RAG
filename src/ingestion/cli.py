"""CLI for document ingestion."""

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from src.config import get_settings
from src.ingestion import InsuranceDocumentChunker, PDFParser

app = typer.Typer(help="Document ingestion CLI")
console = Console()


@app.command()
def parse(
    pdf_path: Path = typer.Option(
        None, "--pdf", "-p", help="Path to PDF file (defaults to configured path)"
    ),
    output: Path = typer.Option(
        None, "--output", "-o", help="Output file for parsed text"
    ),
) -> None:
    """Parse PDF and show extracted text."""
    settings = get_settings()
    pdf_path = pdf_path or settings.pdf_path

    console.print(f"[bold]Parsing:[/bold] {pdf_path}")

    parser = PDFParser(pdf_path)
    pages = parser.parse()

    console.print(f"[green]Extracted {len(pages)} pages[/green]")

    for page in pages:
        console.print(f"\n[bold]Page {page.page_number}[/bold] ({page.char_count} chars)")
        if output is None:
            # Show preview
            preview = page.text[:500] + "..." if len(page.text) > 500 else page.text
            console.print(preview)

    if output:
        full_text = parser.get_full_text()
        output.write_text(full_text, encoding="utf-8")
        console.print(f"[green]Saved to {output}[/green]")


@app.command()
def chunk(
    pdf_path: Path = typer.Option(
        None, "--pdf", "-p", help="Path to PDF file"
    ),
    output: Path = typer.Option(
        None, "--output", "-o", help="Output JSON file for chunks"
    ),
    show_content: bool = typer.Option(
        False, "--content", "-c", help="Show chunk content"
    ),
) -> None:
    """Chunk PDF into structured pieces."""
    settings = get_settings()
    pdf_path = pdf_path or settings.pdf_path

    console.print(f"[bold]Chunking:[/bold] {pdf_path}")

    chunker = InsuranceDocumentChunker(pdf_path)
    chunks = chunker.chunk_from_pdf()

    # Summary table
    table = Table(title="Chunking Summary")
    table.add_column("Coverage Type", style="cyan")
    table.add_column("Count", justify="right")

    coverage_counts: dict[str, int] = {}
    for chunk in chunks:
        coverage_counts[chunk.coverage_type] = coverage_counts.get(chunk.coverage_type, 0) + 1

    for coverage, count in sorted(coverage_counts.items()):
        table.add_row(coverage, str(count))

    console.print(table)
    console.print(f"\n[green]Total chunks: {len(chunks)}[/green]")
    console.print(f"[yellow]Exclusion clauses: {len(chunker.get_exclusion_chunks())}[/yellow]")
    console.print(f"[blue]Claim doc clauses: {len(chunker.get_claim_document_chunks())}[/blue]")

    if show_content:
        for chunk in chunks[:5]:  # Show first 5
            console.print(f"\n[bold]{chunk.citation}[/bold]")
            console.print(chunk.content[:300] + "...")

    if output:
        data = [chunk.to_dict() for chunk in chunks]
        output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"\n[green]Saved to {output}[/green]")


def main() -> None:
    """Entry point."""
    app()


if __name__ == "__main__":
    main()
