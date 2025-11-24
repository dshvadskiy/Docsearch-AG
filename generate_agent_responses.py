#!/usr/bin/env python3
"""
Agent Response Generator

Runs the Agent on a dataset of questions and saves the responses to a JSON file.
This file is then used by `run_deepeval.py` to calculate metrics without re-running the agent.
"""

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

load_dotenv()

app = typer.Typer(
    name="generate-responses",
    help="Generate agent responses for DeepEval",
    add_completion=False,
)
console = Console()


def check_environment():
    """Check if required environment variables are set."""
    import os

    issues = []
    if not os.getenv("GOOGLE_API_KEY"):
        issues.append("GOOGLE_API_KEY not set in environment")
    return issues


@app.command()
def main(
    test_data: Path = typer.Option(
        "data/questions_answers_short.json",
        "--test-data",
        "-t",
        help="Path to test data JSON file",
    ),
    output: Path = typer.Option(
        "eval_results/responses.json",
        "--output",
        "-o",
        help="Save results to JSON file",
    ),
):
    """Run agent on test data and save responses."""
    from agent import Agent

    console.print(
        Panel.fit(
            "[bold blue]Agent Response Generator[/bold blue]",
            subtitle=f"Input: {test_data} | Output: {output}",
        )
    )

    # Check environment
    issues = check_environment()
    if issues:
        console.print("\n[red]✗ Environment Issues:[/red]")
        for issue in issues:
            console.print(f"  • {issue}")
        console.print("\n[yellow]Please fix these issues before continuing.[/yellow]")
        sys.exit(1)

    # Load test data
    try:
        with open(test_data) as f:
            data = json.load(f)
    except Exception as e:
        console.print(f"[red]Error loading test data: {e}[/red]")
        sys.exit(1)

    console.print(f"[cyan]Loaded {len(data)} questions.[/cyan]\n")

    # Initialize agent
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(description="Initializing agent...", total=None)
        try:
            agent = Agent()
            agent.start_chat()
            progress.update(task, description="[green]Agent ready!")
        except Exception as e:
            progress.update(task, description="[red]Agent initialization failed!")
            console.print(f"[red]Error: {e}[/red]")
            sys.exit(1)

    console.print()

    # Generate responses
    results = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(description="Generating responses...", total=len(data))

        for i, item in enumerate(data, 1):
            question = item["question"]
            progress.update(
                task, description=f"Processing {i}/{len(data)}: {question[:30]}..."
            )

            try:
                response = agent.send_message(question)
                
                # Extract relevant fields
                result_item = {
                    "question": question,
                    "expected_answer": item.get("answer"),
                    "actual_answer": response.get("answer", ""),
                    "citations": response.get("citations", []),
                    # We can also store the full raw response if needed, but this should suffice
                }
                results.append(result_item)
                
            except Exception as e:
                console.print(f"[red]Error processing question '{question}': {e}[/red]")
                # Add a failed entry so we keep indices aligned if possible, or just skip
                results.append({
                    "question": question,
                    "expected_answer": item.get("answer"),
                    "actual_answer": "",
                    "citations": [],
                    "error": str(e)
                })

            progress.advance(task)

    # Save results
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(results, f, indent=2)
        console.print(f"\n[green]✓ Saved {len(results)} responses to {output}[/green]")
    except Exception as e:
        console.print(f"\n[red]Error saving results: {e}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    app()
