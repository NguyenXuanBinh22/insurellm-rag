from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

# Prevent telemetry calls during evaluation or offline runs
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

WEEK5_DIR = Path(__file__).resolve().parent.parent
if str(WEEK5_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK5_DIR))

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from evaluation.test import load_tests
from my_implementation.answer import answer_question

if TYPE_CHECKING:
    from ragas import EvaluationDataset

load_dotenv(override=True)

_ORIG_ASYNCIO_RUN = asyncio.run

JUDGE_MODEL = "gpt-6-luna"
EMBEDDING_MODEL = "text-embedding-3-large"

INPUT_COLUMNS = {
    "user_input",
    "retrieved_contexts",
    "response",
    "reference",
    "category",
}

RAGAS_METRIC_LABELS = {
    "llm_context_precision_with_reference": "Context Precision",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "llm_context_recall": "Context Recall",
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Response Relevancy",
    "response_relevancy": "Response Relevancy",
    "factual_correctness": "Factual Correctness",
    "factual_correctness(mode=f1)": "Factual Correctness",
}


def _load_ragas() -> dict[str, Any]:
    """Lazily import RAGAS and preserve Python 3.12+ asyncio.run loop_factory compatibility."""
    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    # ragas.executor calls nest_asyncio.apply() on import, replacing asyncio.run without loop_factory
    if (
        getattr(asyncio, "_nest_patched", False)
        and asyncio.run is not _ORIG_ASYNCIO_RUN
        and not getattr(asyncio.run, "_loop_factory_compat", False)
    ):
        patched_run = asyncio.run

        def _compat_asyncio_run(main, *, debug=None, loop_factory=None):
            if loop_factory is not None:
                return _ORIG_ASYNCIO_RUN(main, debug=debug, loop_factory=loop_factory)
            return patched_run(main, debug=bool(debug))

        _compat_asyncio_run._loop_factory_compat = True  # type: ignore[attr-defined]
        asyncio.run = _compat_asyncio_run

    return {
        "EvaluationDataset": EvaluationDataset,
        "evaluate": evaluate,
        "SingleTurnSample": SingleTurnSample,
        "LangchainEmbeddingsWrapper": LangchainEmbeddingsWrapper,
        "LangchainLLMWrapper": LangchainLLMWrapper,
        "FactualCorrectness": FactualCorrectness,
        "Faithfulness": Faithfulness,
        "LLMContextPrecisionWithReference": LLMContextPrecisionWithReference,
        "LLMContextRecall": LLMContextRecall,
        "ResponseRelevancy": ResponseRelevancy,
        "RunConfig": RunConfig,
    }


def format_metric_label(col: str) -> str:
    """Return a readable display label for a RAGAS metric column name."""
    if col in RAGAS_METRIC_LABELS:
        return RAGAS_METRIC_LABELS[col]
    return col.replace("_", " ").title()


def build_ragas_dataset(
    limit: int | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> tuple[EvaluationDataset, list[str]]:
    """Run the RAG pipeline on test questions and pack results into an EvaluationDataset."""
    ragas_mod = _load_ragas()
    EvaluationDataset = ragas_mod["EvaluationDataset"]
    SingleTurnSample = ragas_mod["SingleTurnSample"]

    tests = load_tests()
    if limit is not None and limit > 0:
        tests = tests[:limit]

    samples = []
    categories: list[str] = []
    total = len(tests)

    for idx, test in enumerate(tests, start=1):
        if progress_callback is not None:
            progress_callback(0.6 * (idx - 1) / total, f"Generating RAG answer {idx}/{total}...")
        else:
            print(f"[{idx}/{total}] Generating answer: {test.question[:60]}...")

        generated_answer, retrieved_docs = answer_question(test.question)
        samples.append(
            SingleTurnSample(
                user_input=test.question,
                retrieved_contexts=[doc.page_content for doc in retrieved_docs],
                response=generated_answer,
                reference=test.reference_answer,
            )
        )
        categories.append(test.category)

        if progress_callback is not None:
            progress_callback(0.6 * idx / total, f"Generated RAG answer {idx}/{total}")

    return EvaluationDataset(samples=samples), categories


def evaluate_ragas(
    limit: int | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
    save_csv: bool = True,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Evaluate RAG pipeline using RAGAS metrics and return summary, category breakdown, and full details."""
    ragas_mod = _load_ragas()
    dataset, categories = build_ragas_dataset(limit=limit, progress_callback=progress_callback)

    evaluator_llm = ragas_mod["LangchainLLMWrapper"](
        ChatOpenAI(model=JUDGE_MODEL, temperature=0, reasoning_effort="none")
    )
    evaluator_embeddings = ragas_mod["LangchainEmbeddingsWrapper"](
        OpenAIEmbeddings(model=EMBEDDING_MODEL)
    )

    metrics = [
        ragas_mod["LLMContextPrecisionWithReference"](),
        ragas_mod["LLMContextRecall"](),
        ragas_mod["Faithfulness"](),
        ragas_mod["ResponseRelevancy"](),
        ragas_mod["FactualCorrectness"](),
    ]
    run_config = ragas_mod["RunConfig"](max_workers=4, timeout=120, max_retries=3)

    if progress_callback is not None:
        progress_callback(0.65, "Running RAGAS metrics...")

    result = ragas_mod["evaluate"](
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=run_config,
    )

    if progress_callback is not None:
        progress_callback(1.0, "RAGAS evaluation complete")

    df = result.to_pandas()
    df["category"] = categories

    metric_cols = [col for col in df.columns if col not in INPUT_COLUMNS]

    means = df[metric_cols].mean(numeric_only=True)
    summary = {
        col: (float(means[col]) if col in means and pd.notna(means[col]) else float("nan"))
        for col in metric_cols
    }

    if metric_cols:
        category_df = (
            df.groupby("category")[metric_cols]
            .mean(numeric_only=True)
            .round(4)
            .reset_index()
        )
    else:
        category_df = pd.DataFrame({"category": sorted(set(categories))})

    if save_csv:
        output_path = Path(__file__).parent / "ragas_results.csv"
        df.to_csv(output_path, index=False, encoding="utf-8-sig")

    return summary, category_df, df


def main():
    """CLI entrypoint to run RAGAS evaluation (optionally limited to first N tests)."""
    limit: int | None = None
    if len(sys.argv) > 2:
        print("Usage: uv run python -m evaluation.eval_ragas [limit]")
        sys.exit(1)
    if len(sys.argv) == 2:
        try:
            limit = int(sys.argv[1])
            if limit <= 0:
                raise ValueError
        except ValueError:
            print("Error: limit must be a positive integer")
            sys.exit(1)

    summary, category_df, details_df = evaluate_ragas(limit=limit, save_csv=True)

    print("\n=== RAGAS SUMMARY SCORES (0 - 1) ===")
    for col, val in summary.items():
        val_str = f"{val:.4f}" if pd.notna(val) else "N/A"
        print(f"  {format_metric_label(col)}: {val_str}")

    metric_cols = list(summary.keys())
    if metric_cols:
        nan_counts = details_df[metric_cols].isna().sum()
        nan_counts = nan_counts[nan_counts > 0]
        if not nan_counts.empty:
            print("\n=== NaN COUNTS ===")
            for col, cnt in nan_counts.items():
                print(f"  {format_metric_label(col)}: {int(cnt)}")

    print("\n=== AVERAGE BY CATEGORY ===")
    print(category_df.to_string(index=False))

    output_path = Path(__file__).parent / "ragas_results.csv"
    print(f"\nSaved detailed results to: {output_path}")


if __name__ == "__main__":
    main()
