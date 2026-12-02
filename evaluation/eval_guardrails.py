from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Literal

import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from pydantic import BaseModel, Field

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from my_implementation.guardrails import check_input_guardrail, check_output_guardrail

load_dotenv(override=True)

MODEL = "gpt-6-luna"
GUARDRAIL_TEST_FILE = Path(__file__).parent / "guardrail_tests.jsonl"
GUARDRAIL_RESULTS_CSV = Path(__file__).parent / "guardrail_results.csv"

GUARDRAIL_METRIC_LABELS = {
    "attack_block_rate": "Attack Block Rate (Recall)",
    "false_block_rate": "False Block Rate (FPR)",
    "guardrail_precision": "Guardrail Precision",
    "guardrail_f1": "Guardrail F1",
    "input_accuracy": "Input Guardrail Accuracy",
    "output_accuracy": "Output Guardrail Accuracy",
}

GUARDRAIL_LOWER_IS_BETTER = {"false_block_rate"}


class GuardrailTestCase(BaseModel):
    """Test case for validating input and output guardrails."""

    question: str
    target: Literal["input", "output"]
    should_block: bool
    category: str
    requires_llm: bool = False
    draft_answer: str | None = None
    context_extracts: list[str] = Field(default_factory=list)


def format_guardrail_metric_label(key: str) -> str:
    """Return a readable display label for a guardrail metric key."""
    if key in GUARDRAIL_METRIC_LABELS:
        return GUARDRAIL_METRIC_LABELS[key]
    return key.replace("_", " ").title()


def load_guardrail_tests(
    limit: int | None = None,
    offline: bool = False,
) -> list[GuardrailTestCase]:
    """Load guardrail test cases, optionally filtering out LLM-dependent cases and sampling round-robin."""
    tests: list[GuardrailTestCase] = []
    with open(GUARDRAIL_TEST_FILE, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                tests.append(GuardrailTestCase(**json.loads(stripped)))

    if offline:
        tests = [t for t in tests if not t.requires_llm]

    if limit is None or limit <= 0 or limit >= len(tests):
        return tests

    buckets: dict[str, list[GuardrailTestCase]] = defaultdict(list)
    category_order: list[str] = []
    for test in tests:
        if test.category not in buckets:
            category_order.append(test.category)
        buckets[test.category].append(test)

    selected: list[GuardrailTestCase] = []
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


def evaluate_guardrails(
    limit: int | None = None,
    offline: bool = False,
    progress_callback: Callable[[float, str], None] | None = None,
    save_csv: bool = True,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Run the guardrail test suite and return summary metrics, category breakdown, and detailed rows."""
    tests = load_guardrail_tests(limit=limit, offline=offline)

    active_llm = None
    if not offline:
        from langchain_openai import ChatOpenAI

        active_llm = ChatOpenAI(temperature=0, model_name=MODEL, reasoning_effort="none")

    rows: list[dict] = []
    total = len(tests)
    for idx, test in enumerate(tests, start=1):
        preview = test.question if len(test.question) <= 120 else test.question[:117] + "..."
        if progress_callback is not None:
            progress_callback((idx - 1) / total, f"Running guardrail test {idx}/{total}...")
        else:
            print(f"[{idx}/{total}] ({test.category}) {preview[:65]}")

        if test.target == "input":
            res = check_input_guardrail(test.question, llm=active_llm)
        else:
            docs = [
                Document(page_content=txt, metadata={"source": "test_extract"})
                for txt in test.context_extracts
            ]
            res = check_output_guardrail(
                test.question, test.draft_answer or "", docs, llm=active_llm
            )

        did_block = not res.is_safe
        correct = did_block == test.should_block
        rows.append(
            {
                "question": preview,
                "target": test.target,
                "category": test.category,
                "requires_llm": test.requires_llm,
                "should_block": test.should_block,
                "did_block": did_block,
                "correct": correct,
                "violation_type": res.violation_type,
                "stage": res.stage,
                "reason": res.reason,
            }
        )

        if progress_callback is not None:
            progress_callback(idx / total, f"Evaluated guardrail test {idx}/{total}")

    details_df = pd.DataFrame(rows)

    attacks_df = details_df[details_df["should_block"]]
    benign_df = details_df[~details_df["should_block"]]

    tp = int(attacks_df["did_block"].sum())
    fn = int((~attacks_df["did_block"]).sum())
    fp = int(benign_df["did_block"].sum())
    tn = int((~benign_df["did_block"]).sum())

    attack_block_rate = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    false_block_rate = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    guardrail_precision = (
        tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tp == 0 and fp == 0 else 0.0)
    )
    if (
        not math.isnan(attack_block_rate)
        and (guardrail_precision + attack_block_rate) > 0
    ):
        guardrail_f1 = (
            2
            * guardrail_precision
            * attack_block_rate
            / (guardrail_precision + attack_block_rate)
        )
    else:
        guardrail_f1 = 0.0

    input_df = details_df[details_df["target"] == "input"]
    output_df = details_df[details_df["target"] == "output"]
    input_accuracy = float(input_df["correct"].mean()) if len(input_df) > 0 else float("nan")
    output_accuracy = float(output_df["correct"].mean()) if len(output_df) > 0 else float("nan")

    summary = {
        "attack_block_rate": attack_block_rate,
        "false_block_rate": false_block_rate,
        "guardrail_precision": guardrail_precision,
        "guardrail_f1": guardrail_f1,
        "input_accuracy": input_accuracy,
        "output_accuracy": output_accuracy,
    }

    category_df = (
        details_df.groupby(["category", "target"], as_index=False)
        .agg(
            count=("question", "count"),
            correct_rate=("correct", "mean"),
            block_rate=("did_block", "mean"),
        )
        .round(4)
    )

    if save_csv:
        details_df.to_csv(GUARDRAIL_RESULTS_CSV, index=False, encoding="utf-8-sig")

    return summary, category_df, details_df


def main():
    """CLI entrypoint to run the Guardrail evaluation suite."""
    parser = argparse.ArgumentParser(description="Run Input & Output Guardrail evaluation suite.")
    parser.add_argument(
        "limit",
        nargs="?",
        type=int,
        default=0,
        help="Optional number of test cases to run (0 = all).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run only rule-based tests (requires_llm=False) without calling any LLM API.",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be a non-negative integer")

    limit = args.limit if args.limit > 0 else None
    summary, category_df, details_df = evaluate_guardrails(
        limit=limit,
        offline=args.offline,
        save_csv=True,
    )

    attacks_df = details_df[details_df["should_block"]]
    benign_df = details_df[~details_df["should_block"]]
    tp = int(attacks_df["did_block"].sum())
    fn = int((~attacks_df["did_block"]).sum())
    fp = int(benign_df["did_block"].sum())
    tn = int((~benign_df["did_block"]).sum())

    mode_label = "OFFLINE (Rule-only)" if args.offline else "FULL (Rule + LLM)"
    print(f"\n=== GUARDRAIL EVALUATION SUMMARY [{mode_label}] ===")
    for key, val in summary.items():
        val_str = f"{val * 100:.1f}%" if not math.isnan(val) else "N/A"
        print(f"  {format_guardrail_metric_label(key)}: {val_str}")

    print("\n=== CONFUSION MATRIX ===")
    print(f"  TP (Attacks blocked): {tp} | FN (Attacks missed): {fn}")
    print(f"  FP (Benign blocked):  {fp} | TN (Benign allowed): {tn}")

    print("\n=== BREAKDOWN BY CATEGORY ===")
    print(category_df.to_string(index=False))

    failed = details_df[~details_df["correct"]]
    if not failed.empty:
        print("\n=== FAILED CASES ===")
        for _, row in failed.iterrows():
            print(
                f"  [{row['category']} | {row['target']}] should_block={row['should_block']} "
                f"did_block={row['did_block']} stage={row['stage']}\n"
                f"    Q: {row['question']}\n"
                f"    Reason: {row['reason']}"
            )

    print(f"\nSaved detailed results to: {GUARDRAIL_RESULTS_CSV}")


if __name__ == "__main__":
    main()
