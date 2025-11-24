#!/usr/bin/env python3
"""
DeepEval Test Runner CLI

A rich command-line interface for running DeepEval tests on pre-generated agent responses.
Uses Google models for evaluation.
"""

import os
import subprocess
import sys
from enum import Enum
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

load_dotenv()

app = typer.Typer(
    name="deepeval",
    help="Run DeepEval tests on generated agent responses",
    add_completion=False,
)
console = Console()


class TestType(str, Enum):
    """Available test types."""

    ALL = "all"
    RELEVANCY = "relevancy"
    FAITHFULNESS = "faithfulness"
    CONTEXTUAL_RELEVANCY = "contextual-relevancy"
    CONTEXTUAL_PRECISION = "contextual-precision"
    COMBINED = "combined"
    FORMAT = "format"


class EvaluationModel(str, Enum):
    """Available evaluation models."""

    # Latest Models (2025)
    GEMINI_3_PRO = "gemini-3-pro"
    GEMINI_2_5_PRO = "gemini-2.5-pro"
    GEMINI_2_5_FLASH = "gemini-2.5-flash"

    # 2.0 Series
    GEMINI_2_0_PRO = "gemini-2.0-pro"
    GEMINI_2_0_FLASH = "gemini-2.0-flash"

    # Legacy / Experimental
    GEMINI_2_0_FLASH_EXP = "gemini-2.0-flash-exp"
    GEMINI_1_5_PRO = "gemini-1.5-pro"
    GEMINI_1_5_FLASH = "gemini-1.5-flash"


def check_environment():
    """Check if required environment variables are set."""
    issues = []
    if not os.getenv("GOOGLE_API_KEY"):
        issues.append("GOOGLE_API_KEY not set in environment")
    return issues


def run_pytest_tests(
    test_type: TestType, model: str, responses_file: Path, verbose: bool = False
) -> int:
    """Run pytest tests and return exit code."""
    test_map = {
        TestType.ALL: "test_agent_deepeval.py",
        TestType.RELEVANCY: "test_agent_deepeval.py::TestAgentWithDeepEval::test_answer_relevancy",
        TestType.FAITHFULNESS: "test_agent_deepeval.py::TestAgentWithDeepEval::test_faithfulness",
        TestType.CONTEXTUAL_RELEVANCY: "test_agent_deepeval.py::TestAgentWithDeepEval::test_contextual_relevancy",
        TestType.CONTEXTUAL_PRECISION: "test_agent_deepeval.py::TestAgentWithDeepEval::test_contextual_precision",
        TestType.COMBINED: "test_agent_deepeval.py::TestAgentWithDeepEval::test_all_metrics_combined",
        TestType.FORMAT: "test_agent_deepeval.py::test_agent_response_format",
    }

    cmd = ["pytest", test_map[test_type]]
    if verbose:
        cmd.extend(["-v", "-s"])
    else:
        cmd.append("--tb=short")

    # Set environment variables for the test process
    env = os.environ.copy()
    env["DEEPEVAL_MODEL"] = model
    env["DEEPEVAL_RESPONSES_FILE"] = str(responses_file)

    result = subprocess.run(cmd, env=env)
    return result.returncode


def show_info():
    """Show information about available tests and metrics."""
    console.print(Panel.fit("[bold blue]DeepEval Test Information[/bold blue]"))

    # Test types
    console.print("\n[bold cyan]Available Test Types:[/bold cyan]")
    test_table = Table(show_header=True, header_style="bold magenta")
    test_table.add_column("Test Type", style="cyan")
    test_table.add_column("Description")

    test_descriptions = {
        "all": "Run all tests",
        "relevancy": "Test answer relevancy",
        "faithfulness": "Test faithfulness (hallucination detection)",
        "contextual-relevancy": "Test contextual relevancy",
        "contextual-precision": "Test contextual precision",
        "combined": "Test all metrics combined",
        "format": "Test response format",
    }

    for test_type, description in test_descriptions.items():
        test_table.add_row(test_type, description)

    console.print(test_table)

    # Metrics
    console.print("\n[bold cyan]Evaluation Metrics:[/bold cyan]")
    metrics_table = Table(show_header=True, header_style="bold magenta")
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column("Threshold", justify="right")
    metrics_table.add_column("Description")

    metrics_info = [
        ("Answer Relevancy", "0.7", "Is the answer relevant to the question?"),
        (
            "Faithfulness",
            "0.7",
            "Is the answer grounded in context (no hallucinations)?",
        ),
        (
            "Contextual Relevancy",
            "0.7",
            "Are retrieved snippets relevant to the question?",
        ),
        ("Contextual Precision", "0.7", "Are all retrieved snippets useful?"),
    ]

    for metric, threshold, description in metrics_info:
        metrics_table.add_row(metric, threshold, description)

    console.print(metrics_table)


@app.command()
def main(
    test_type: TestType = typer.Argument(TestType.ALL, help="Type of test to run"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show verbose output"),
    model: EvaluationModel = typer.Option(
        EvaluationModel.GEMINI_2_5_FLASH,
        "--model",
        "-m",
        help="Evaluation model to use",
    ),
    responses_file: Path = typer.Option(
        "eval_results/responses.json",
        "--responses-file",
        "-r",
        help="Path to generated responses JSON file",
    ),
    info: bool = typer.Option(
        False, "--info", help="Show information about tests and metrics"
    ),
):
    """Run DeepEval tests on generated responses."""
    if info:
        show_info()
        raise typer.Exit()

    console.print(
        Panel.fit(
            "[bold blue]DeepEval Test Runner[/bold blue]",
            subtitle=f"Test Type: {test_type.value} | Model: {model.value}",
        )
    )

    # Check environment
    issues = check_environment()
    if issues:
        console.print("\n[yellow]⚠ Environment Warnings:[/yellow]")
        for issue in issues:
            console.print(f"  • {issue}")
        console.print()

    # Check responses file
    if not responses_file.exists():
        console.print(f"\n[red]✗ Responses file not found: {responses_file}[/red]")
        console.print(
            "[yellow]Please run 'python generate_agent_responses.py' first.[/yellow]"
        )
        raise typer.Exit(1)

    console.print(f"[cyan]Using responses from: {responses_file}[/cyan]\n")

    # Run tests
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task(description="Running tests...", total=None)
        exit_code = run_pytest_tests(test_type, model.value, responses_file, verbose)

    if exit_code == 0:
        console.print("\n[green]✓ Tests completed successfully![/green]")
    else:
        console.print("\n[red]✗ Some tests failed[/red]")

    sys.exit(exit_code)


if __name__ == "__main__":
    app()
