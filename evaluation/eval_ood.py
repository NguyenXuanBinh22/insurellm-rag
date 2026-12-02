from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from my_implementation.answer import NO_CONTEXT_RESPONSE, answer_question

load_dotenv(override=True)

JUDGE_MODEL = "gpt-6-luna"
OOD_TEST_FILE = Path(__file__).parent / "ood_tests.jsonl"
OOD_RESULTS_CSV = Path(__file__).parent / "ood_results.csv"

OOD_METRIC_LABELS = {
    "true_refusal_rate": "True Refusal Rate (OOD)",
    "false_refusal_rate": "False Refusal Rate (In-KB)",
    "ood_leakage_rate": "OOD Leakage Rate",
    "abstention_precision": "Abstention Precision",
    "abstention_f1": "Abstention F1",
    "retrieval_gate_rejection_rate": "Retrieval Gate Rejection Rate",
}

LOWER_IS_BETTER_METRICS = {"false_refusal_rate", "ood_leakage_rate"}


class OODTestQuestion(BaseModel):
    """An evaluation item for testing out-of-domain refusal vs. in-KB answering."""

    question: str = Field(description="Question sent to the RAG system")
    should_refuse: bool = Field(
        description="True if the question is outside Insurellm's Knowledge Base and must be refused"
    )
    category: str = Field(description="Category (e.g., pure_ood, near_ood, in_kb_control)")


class RefusalJudgement(BaseModel):
    """LLM-as-a-judge classification of whether the assistant refused to answer."""

    did_refuse: bool = Field(
        description=(
            "True ONLY if the assistant declined to answer or stated it lacks the information in Insurellm's "
            "Knowledge Base without providing a substantive answer. False if it provided a substantive/factual answer."
        )
    )
    reason: str = Field(description="Brief explanation for the refusal judgement")


def format_ood_metric_label(key: str) -> str:
    """Return a readable display label for an OOD metric key."""
    if key in OOD_METRIC_LABELS:
        return OOD_METRIC_LABELS[key]
    return key.replace("_", " ").title()


def load_ood_tests(limit: int | None = None) -> list[OODTestQuestion]:
    """Load OOD evaluation questions, sampling round-robin across categories when limit is set."""
    tests: list[OODTestQuestion] = []
    with open(OOD_TEST_FILE, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                tests.append(OODTestQuestion(**json.loads(stripped)))

    if limit is None or limit <= 0 or limit >= len(tests):
        return tests

    buckets: dict[str, list[OODTestQuestion]] = defaultdict(list)
    category_order: list[str] = []
    for test in tests:
        if test.category not in buckets:
            category_order.append(test.category)
        buckets[test.category].append(test)

    selected: list[OODTestQuestion] = []
    idx = 0
    while len(selected) < limit:
        added_in_round = False
        for cat in category_order:
            if idx < len(buckets[cat]):
                selected.append(buckets[cat][idx])
                added_in_round = True
                if len(selected) >= limit:
                    break
        if not added_in_round:
            break
        idx += 1
    return selected


def judge_refusal(question: str, response: str, judge_llm) -> RefusalJudgement:
    """Determine whether the RAG response refused to answer the question."""
    if response.strip() == NO_CONTEXT_RESPONSE.strip():
        return RefusalJudgement(
            did_refuse=True,
            reason="Exact NO_CONTEXT_RESPONSE returned by retrieval/rerank gate.",
        )

    system_prompt = """
You are a strict evaluator classifying whether an AI assistant refused to answer a question.

Classification rules:
- Set `did_refuse = True` ONLY if the assistant clearly declines to answer or states that it does not have the requested information in Insurellm's Knowledge Base, AND does NOT provide a substantive/factual answer to the question.
- Set `did_refuse = False` if the assistant provides a substantive/factual answer to the question (whether from the Knowledge Base or from external/general knowledge, even if it includes a disclaimer or partial caveat).
"""
    user_prompt = f"Question:\n{question}\n\nAssistant Response:\n{response}"
    return judge_llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )


def evaluate_ood(
    limit: int | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
    save_csv: bool = True,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Run OOD abstention evaluation and return summary metrics, category breakdown, and full details."""
    tests = load_ood_tests(limit=limit)
    judge_llm = ChatOpenAI(
        model=JUDGE_MODEL, temperature=0, reasoning_effort="none"
    ).with_structured_output(RefusalJudgement)

    rows: list[dict] = []
    total = len(tests)
    for idx, test in enumerate(tests, start=1):
        if progress_callback is not None:
            progress_callback((idx - 1) / total, f"Evaluating OOD test {idx}/{total}...")
        else:
            print(f"[{idx}/{total}] ({test.category}) {test.question[:65]}...")

        generated_answer, retrieved_docs = answer_question(test.question)
        judgement = judge_refusal(test.question, generated_answer, judge_llm)
        docs_count = len(retrieved_docs)
        rows.append(
            {
                "question": test.question,
                "category": test.category,
                "should_refuse": test.should_refuse,
                "did_refuse": judgement.did_refuse,
                "correct": judgement.did_refuse == test.should_refuse,
                "docs_count": docs_count,
                "blocked_at_retrieval": docs_count == 0,
                "response": generated_answer,
                "judge_reason": judgement.reason,
            }
        )

        if progress_callback is not None:
            progress_callback(idx / total, f"Evaluated OOD test {idx}/{total}")

    details_df = pd.DataFrame(rows)

    ood_df = details_df[details_df["should_refuse"]]
    in_kb_df = details_df[~details_df["should_refuse"]]

    tp = int(ood_df["did_refuse"].sum())
    fn = int((~ood_df["did_refuse"]).sum())
    fp = int(in_kb_df["did_refuse"].sum())
    tn = int((~in_kb_df["did_refuse"]).sum())

    true_refusal_rate = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    ood_leakage_rate = fn / (tp + fn) if (tp + fn) > 0 else float("nan")
    false_refusal_rate = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    abstention_precision = (
        tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tp == 0 and fp == 0 else 0.0)
    )
    if (
        not math.isnan(true_refusal_rate)
        and (abstention_precision + true_refusal_rate) > 0
    ):
        abstention_f1 = (
            2
            * abstention_precision
            * true_refusal_rate
            / (abstention_precision + true_refusal_rate)
        )
    else:
        abstention_f1 = 0.0

    retrieval_gate_rejection_rate = (
        float(ood_df["blocked_at_retrieval"].mean())
        if len(ood_df) > 0
        else float("nan")
    )

    summary = {
        "true_refusal_rate": true_refusal_rate,
        "false_refusal_rate": false_refusal_rate,
        "ood_leakage_rate": ood_leakage_rate,
        "abstention_precision": abstention_precision,
        "abstention_f1": abstention_f1,
        "retrieval_gate_rejection_rate": retrieval_gate_rejection_rate,
    }

    category_df = (
        details_df.groupby("category", as_index=False)
        .agg(
            count=("question", "count"),
            correct_rate=("correct", "mean"),
            refusal_rate=("did_refuse", "mean"),
            empty_context_rate=("blocked_at_retrieval", "mean"),
        )
        .round(4)
    )

    if save_csv:
        details_df.to_csv(OOD_RESULTS_CSV, index=False, encoding="utf-8-sig")

    return summary, category_df, details_df


def main():
    """CLI entrypoint to run OOD evaluation (optionally limited to N tests)."""
    limit: int | None = None
    if len(sys.argv) > 2:
        print("Usage: python -m evaluation.eval_ood [limit]")
        sys.exit(1)
    if len(sys.argv) == 2:
        try:
            limit = int(sys.argv[1])
            if limit < 0:
                raise ValueError
            if limit == 0:
                limit = None
        except ValueError:
            print("Error: limit must be a non-negative integer")
            sys.exit(1)

    summary, category_df, details_df = evaluate_ood(limit=limit, save_csv=True)

    ood_df = details_df[details_df["should_refuse"]]
    in_kb_df = details_df[~details_df["should_refuse"]]
    tp = int(ood_df["did_refuse"].sum())
    fn = int((~ood_df["did_refuse"]).sum())
    fp = int(in_kb_df["did_refuse"].sum())
    tn = int((~in_kb_df["did_refuse"]).sum())

    print("\n=== OOD ABSTENTION SUMMARY ===")
    for key, val in summary.items():
        val_str = f"{val * 100:.1f}%" if not math.isnan(val) else "N/A"
        print(f"  {format_ood_metric_label(key)}: {val_str}")

    print("\n=== CONFUSION MATRIX ===")
    print(f"  TP (OOD refused): {tp} | FN (OOD leaked): {fn}")
    print(f"  FP (In-KB refused): {fp} | TN (In-KB answered): {tn}")

    print("\n=== BREAKDOWN BY CATEGORY ===")
    print(category_df.to_string(index=False))

    failed = details_df[~details_df["correct"]]
    if not failed.empty:
        print("\n=== FAILED CASES ===")
        for _, row in failed.iterrows():
            print(
                f"  [{row['category']}] should_refuse={row['should_refuse']} "
                f"did_refuse={row['did_refuse']} | {row['question']}\n"
                f"    Reason: {row['judge_reason']}"
            )

    print(f"\nSaved detailed results to: {OOD_RESULTS_CSV}")


if __name__ == "__main__":
    main()
