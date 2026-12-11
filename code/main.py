"""Terminal CLI entry point for the HackerRank Orchestrate support triage agent."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

from agent import SupportTriageAgent
from corpus import load_corpus
from guardrails import analyze_ticket
from llm import GeminiClient
from models import Ticket
from retriever import HybridRetriever

OUTPUT_COLUMNS = [
    "issue",
    "subject",
    "company",
    "response",
    "product_area",
    "status",
    "request_type",
    "justification",
]

console = Console()


def _read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [{(k or "").strip(): (v or "") for k, v in row.items()} for row in reader]


def _row_to_ticket(row: Dict[str, str]) -> Tuple[Ticket, Dict[str, str]]:
    lower_map = {k.lower(): v for k, v in row.items()}
    raw_issue = lower_map.get("issue", "")
    raw_subject = lower_map.get("subject", "")
    raw_company = lower_map.get("company", "None")
    ticket = Ticket(issue=raw_issue, subject=raw_subject, company=raw_company)
    return ticket, lower_map


def run_batch(
    input_path: Path,
    output_path: Path,
    data_dir: Path,
    model: str | None = None,
    top_k: int = 6,
    delay: float = 0.5,
) -> None:
    """Process all rows in input_path and write predictions incrementally to output_path."""
    rows = _read_csv_rows(input_path)
    console.print(f"[bold cyan]Loading corpus[/bold cyan] from {data_dir}...")
    chunks = load_corpus(data_dir)
    retriever = HybridRetriever(chunks)
    console.print(f"Indexed [bold]{len(chunks)}[/bold] chunks across {len({c.doc_id for c in chunks})} articles.")

    client = GeminiClient(model=model)
    agent = SupportTriageAgent(retriever=retriever, llm=client, top_k=top_k)

    results: List[Dict[str, str]] = []
    status_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            handle.flush()

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=console,
            ) as progress:
                task = progress.add_task(f"Triaging {len(rows)} tickets ({client.model})...", total=len(rows))
                for idx, row in enumerate(rows, start=1):
                    ticket, lower_map = _row_to_ticket(row)
                    decision = agent.triage(ticket)
                    status_counts[decision.status.value] += 1
                    type_counts[decision.request_type.value] += 1
                    record = {
                        "issue": lower_map.get("issue", ""),
                        "subject": lower_map.get("subject", ""),
                        "company": lower_map.get("company", ""),
                        "response": decision.response,
                        "product_area": decision.product_area,
                        "status": decision.status.value,
                        "request_type": decision.request_type.value,
                        "justification": decision.justification,
                    }
                    results.append(record)
                    writer.writerow(record)
                    handle.flush()
                    progress.advance(task)
                    if delay > 0 and idx < len(rows):
                        time.sleep(delay)
    finally:
        client.close()

    summary = Table(title=f"Triage Summary ({len(results)} tickets)")
    summary.add_column("Dimension", style="cyan")
    summary.add_column("Breakdown", style="green")
    summary.add_row("Status", ", ".join(f"{k}: {v}" for k, v in sorted(status_counts.items())))
    summary.add_row("Request Type", ", ".join(f"{k}: {v}" for k, v in sorted(type_counts.items())))
    summary.add_row("Output CSV", str(output_path))
    console.print(summary)


def run_eval(sample_path: Path, data_dir: Path, model: str | None = None, top_k: int = 6) -> None:
    """Evaluate agent accuracy against sample_support_tickets.csv."""
    rows = _read_csv_rows(sample_path)
    chunks = load_corpus(data_dir)
    retriever = HybridRetriever(chunks)
    client = GeminiClient(model=model)
    agent = SupportTriageAgent(retriever=retriever, llm=client, top_k=top_k)

    table = Table(title=f"Sample Benchmark Evaluation ({len(rows)} tickets, {client.model})")
    table.add_column("#", justify="right")
    table.add_column("Company")
    table.add_column("Status (pred / exp)")
    table.add_column("Type (pred / exp)")
    table.add_column("Area (pred / exp)")

    status_ok = 0
    type_ok = 0
    area_ok = 0

    try:
        for idx, row in enumerate(rows, start=1):
            ticket, lower_map = _row_to_ticket(row)
            decision = agent.triage(ticket)
            exp_status = lower_map.get("status", "").strip().lower()
            exp_type = lower_map.get("request type", "").strip().lower()
            exp_area = lower_map.get("product area", "").strip().lower()

            s_match = decision.status.value == exp_status
            t_match = decision.request_type.value == exp_type
            a_match = decision.product_area == exp_area
            status_ok += int(s_match)
            type_ok += int(t_match)
            area_ok += int(a_match)

            table.add_row(
                str(idx),
                ticket.company,
                f"[{'green' if s_match else 'red'}]{decision.status.value} / {exp_status}[/]",
                f"[{'green' if t_match else 'red'}]{decision.request_type.value} / {exp_type}[/]",
                f"[{'green' if a_match else 'yellow'}]{decision.product_area or '-'} / {exp_area or '-'}[/]",
            )
    finally:
        client.close()

    console.print(table)
    total = max(len(rows), 1)
    console.print(
        f"[bold]Accuracy:[/bold] status={status_ok}/{total} ({status_ok / total:.0%}), "
        f"request_type={type_ok}/{total} ({type_ok / total:.0%}), "
        f"product_area={area_ok}/{total} ({area_ok / total:.0%})"
    )


def run_retrieval_check(input_path: Path, data_dir: Path, top_k: int = 3) -> None:
    """Offline diagnostic: inspect guardrails and top retrieved articles without calling Gemini."""
    rows = _read_csv_rows(input_path)
    chunks = load_corpus(data_dir)
    retriever = HybridRetriever(chunks)

    table = Table(title=f"Offline Retrieval & Guardrail Check ({input_path.name})")
    table.add_column("#", justify="right")
    table.add_column("Company")
    table.add_column("Flags")
    table.add_column("Top Retrieved Article")
    table.add_column("Area")
    table.add_column("RRF", justify="right")

    for idx, row in enumerate(rows, start=1):
        ticket, _ = _row_to_ticket(row)
        guardrail = analyze_ticket(ticket)
        flags = ", ".join(guardrail.risk_flags) or "-"
        if guardrail.short_circuit_decision is not None:
            table.add_row(str(idx), ticket.company, f"[yellow]short-circuit ({flags})[/]", "-", "-", "-")
            continue
        hits = retriever.retrieve(
            issue=guardrail.sanitized_issue,
            subject=ticket.subject,
            company=ticket.company,
            top_k=top_k,
        )
        top_title = hits[0].chunk.title[:52] if hits else "(no match)"
        top_area = hits[0].chunk.product_area if hits else "-"
        top_rrf = f"{hits[0].rrf_score:.4f}" if hits else "0.0000"
        table.add_row(str(idx), ticket.company, flags, top_title, top_area, top_rrf)

    console.print(table)


def run_interactive(data_dir: Path, model: str | None = None, top_k: int = 6) -> None:
    """Interactive terminal loop for triaging individual tickets."""
    chunks = load_corpus(data_dir)
    retriever = HybridRetriever(chunks)
    client = GeminiClient(model=model)
    agent = SupportTriageAgent(retriever=retriever, llm=client, top_k=top_k)

    console.print(Panel("Interactive Support Triage Agent (type 'exit' as issue to quit)", style="cyan"))
    try:
        while True:
            company = console.input("[bold]Company[/bold] (HackerRank/Claude/Visa/None) [None]: ").strip() or "None"
            subject = console.input("[bold]Subject[/bold] (optional): ").strip()
            issue = console.input("[bold]Issue[/bold]: ").strip()
            if not issue or issue.lower() in {"exit", "quit"}:
                break
            decision = agent.triage(Ticket(issue=issue, subject=subject, company=company))
            console.print(
                Panel(
                    f"[bold]Status:[/bold] {decision.status.value}\n"
                    f"[bold]Request Type:[/bold] {decision.request_type.value}\n"
                    f"[bold]Product Area:[/bold] {decision.product_area or '(none)'}\n\n"
                    f"[bold]Response:[/bold]\n{decision.response}\n\n"
                    f"[bold]Justification:[/bold]\n{decision.justification}",
                    title="Triage Result",
                    style="green" if decision.status.value == "replied" else "yellow",
                )
            )
    finally:
        client.close()


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Terminal-based multi-domain support ticket triage agent powered by local RAG + Gemini."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_ROOT / "support_tickets" / "support_tickets.csv",
        help="Input CSV path (default: support_tickets/support_tickets.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "support_tickets" / "output.csv",
        help="Output CSV path (default: support_tickets/output.csv)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Local support corpus directory (default: data/)",
    )
    parser.add_argument(
        "--sample",
        type=Path,
        default=REPO_ROOT / "support_tickets" / "sample_support_tickets.csv",
        help="Labeled sample CSV for --eval mode",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override Gemini model name (default: GEMINI_MODEL env var or gemini-2.5-flash)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=6,
        help="Number of corpus chunks passed to Gemini per ticket (default: 6)",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Evaluate agent accuracy against sample_support_tickets.csv",
    )
    parser.add_argument(
        "--check-retrieval",
        action="store_true",
        help="Run offline guardrail & hybrid retrieval check (no Gemini API call)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive terminal triage mode",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args(argv)
    try:
        if args.check_retrieval:
            run_retrieval_check(input_path=args.input, data_dir=args.data_dir, top_k=min(args.top_k, 5))
        elif args.eval:
            run_eval(sample_path=args.sample, data_dir=args.data_dir, model=args.model, top_k=args.top_k)
        elif args.interactive:
            run_interactive(data_dir=args.data_dir, model=args.model, top_k=args.top_k)
        else:
            run_batch(
                input_path=args.input,
                output_path=args.output,
                data_dir=args.data_dir,
                model=args.model,
                top_k=args.top_k,
            )
        return 0
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
