"""Run evaluation and generate report.

Usage: python -m eval.run [OPTIONS]

Options:
    --mock          Use mock LLM (no API calls)
    --test-ids      Comma-separated test IDs to run (default: all)
    --output        Output file for JSON report
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from tabulate import tabulate

from src.agent import AgentPlanner, AgentTools, ConversationMemory
from src.config import get_settings
from src.ingestion import InsuranceDocumentChunker
from src.llm import get_llm_provider
from src.retrieval import HybridRetriever
from src.utils import setup_logging, get_logger

from .dataset import EVAL_DATASET, get_eval_dataset, get_test_case
from .metrics import Evaluator, EvalResult

logger = get_logger(__name__)


def run_evaluation(
    test_ids: list[str] | None = None,
    use_mock: bool = False,
    output_path: Path | None = None,
) -> dict:
    """Run evaluation on specified test cases.

    Args:
        test_ids: List of test IDs to run (None = all)
        use_mock: Use mock LLM
        output_path: Path to save JSON report

    Returns:
        Evaluation report as dict
    """
    setup_logging("INFO")
    settings = get_settings()

    if use_mock:
        settings.use_mock_llm = True
        logger.info("using_mock_llm")

    # Initialize components
    logger.info("initializing_components")
    llm = get_llm_provider(settings)

    # Check if index exists
    vector_dir = settings.vector_store_dir
    if vector_dir.exists() and any(vector_dir.iterdir()):
        logger.info("loading_existing_index")
        retriever = HybridRetriever(llm_provider=llm, settings=settings)
        if settings.bm25_index_path.exists():
            retriever.load_bm25_index()
    else:
        logger.info("building_new_index")
        chunker = InsuranceDocumentChunker(settings.pdf_path)
        chunks = chunker.chunk_from_pdf()
        retriever = HybridRetriever(llm_provider=llm, chunks=chunks, settings=settings)
        retriever.save_bm25_index()

    tools = AgentTools(retriever)
    memory = ConversationMemory()
    agent = AgentPlanner(llm, tools, memory, settings)
    evaluator = Evaluator(agent, llm)

    # Select test cases
    if test_ids:
        test_cases = [get_test_case(tid) for tid in test_ids if get_test_case(tid)]
    else:
        test_cases = get_eval_dataset()

    logger.info("running_evaluation", test_count=len(test_cases))

    # Run evaluation
    all_results: list[EvalResult] = []

    for tc in test_cases:
        logger.info("evaluating_test_case", test_id=tc.id, category=tc.category)

        if tc.is_multi_turn:
            results = evaluator.evaluate_multi_turn(tc)
            all_results.extend(results)
        else:
            result = evaluator.evaluate_single(tc)
            all_results.append(result)

    # Aggregate metrics
    report = _generate_report(all_results, test_cases)

    # Save report
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        logger.info("report_saved", path=str(output_path))

    # Print summary
    _print_summary(report)

    return report


def _generate_report(results: list[EvalResult], test_cases: list) -> dict:
    """Generate evaluation report from results."""
    successful = [r for r in results if r.success]

    # Aggregate metrics
    metrics_agg = {}
    metric_names = ["retrieval_hit_rate", "citation_correctness", "tool_choice_correct",
                    "groundedness", "latency_seconds", "iterations"]

    for name in metric_names:
        values = []
        for r in successful:
            for m in r.metrics:
                if m.name == name:
                    values.append(m.value)
                    break

        if values:
            metrics_agg[name] = {
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
                "count": len(values),
            }

    # Individual results
    individual_results = []
    for r in results:
        individual_results.append({
            "test_id": r.test_id,
            "question": r.question,
            "success": r.success,
            "error": r.error,
            "latency_seconds": r.latency_seconds,
            "metrics": r.metric_dict,
            "answer_preview": r.answer[:200] + "..." if len(r.answer) > 200 else r.answer,
        })

    return {
        "timestamp": datetime.now().isoformat(),
        "total_tests": len(results),
        "successful_tests": len(successful),
        "failed_tests": len(results) - len(successful),
        "metrics_aggregate": metrics_agg,
        "individual_results": individual_results,
    }


def _print_summary(report: dict) -> None:
    """Print evaluation summary to console."""
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)

    print(f"\nTimestamp: {report['timestamp']}")
    print(f"Total Tests: {report['total_tests']}")
    print(f"Successful: {report['successful_tests']}")
    print(f"Failed: {report['failed_tests']}")

    print("\n" + "-" * 60)
    print("AGGREGATE METRICS")
    print("-" * 60)

    metrics_data = []
    for name, stats in report["metrics_aggregate"].items():
        metrics_data.append({
            "Metric": name,
            "Mean": f"{stats['mean']:.3f}",
            "Min": f"{stats['min']:.3f}",
            "Max": f"{stats['max']:.3f}",
            "Count": stats['count'],
        })

    if metrics_data:
        print(tabulate(metrics_data, headers="keys", tablefmt="grid"))

    print("\n" + "-" * 60)
    print("INDIVIDUAL RESULTS")
    print("-" * 60)

    results_data = []
    for r in report["individual_results"]:
        status = "✓" if r["success"] else "✗"
        results_data.append({
            "ID": r["test_id"],
            "Status": status,
            "Latency": f"{r['latency_seconds']:.2f}s",
            "Hit Rate": f"{r['metrics'].get('retrieval_hit_rate', 0):.2f}",
            "Citations": f"{r['metrics'].get('citation_correctness', 0):.2f}",
            "Question": r["question"][:40] + "..." if len(r["question"]) > 40 else r["question"],
        })

    print(tabulate(results_data, headers="keys", tablefmt="grid"))

    print("\n" + "=" * 60)


def main():
    """Entry point for evaluation."""
    parser = argparse.ArgumentParser(description="Run Agentic RAG evaluation")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock LLM (no API calls)",
    )
    parser.add_argument(
        "--test-ids",
        type=str,
        help="Comma-separated test IDs to run",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/results/report.json"),
        help="Output file for JSON report",
    )

    args = parser.parse_args()

    test_ids = args.test_ids.split(",") if args.test_ids else None

    run_evaluation(
        test_ids=test_ids,
        use_mock=args.mock,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
