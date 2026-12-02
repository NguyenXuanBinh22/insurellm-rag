import math
import gradio as gr
import pandas as pd
from collections import defaultdict
from dotenv import load_dotenv

from evaluation.eval import evaluate_all_retrieval, evaluate_all_answers
from evaluation.eval_guardrails import (
    GUARDRAIL_LOWER_IS_BETTER,
    evaluate_guardrails,
    format_guardrail_metric_label,
)
from evaluation.eval_ood import (
    LOWER_IS_BETTER_METRICS,
    evaluate_ood,
    format_ood_metric_label,
)
from evaluation.eval_ragas import evaluate_ragas, format_metric_label

load_dotenv(override=True)

# Color coding thresholds - Retrieval
MRR_GREEN = 0.9
MRR_AMBER = 0.75
NDCG_GREEN = 0.9
NDCG_AMBER = 0.75
COVERAGE_GREEN = 90.0
COVERAGE_AMBER = 75.0

# Color coding thresholds - Answer (1-5 scale)
ANSWER_GREEN = 4.5
ANSWER_AMBER = 4.0

# Color coding thresholds - RAGAS (0-1 scale)
RAGAS_GREEN = 0.85
RAGAS_AMBER = 0.70

# Color coding thresholds - OOD (0-100 percentage scale)
OOD_HIGH_GREEN = 90.0
OOD_HIGH_AMBER = 75.0
OOD_LOW_GREEN = 5.0
OOD_LOW_AMBER = 15.0

# helper functions for color coding and formatting metrics
def get_color(value: float, metric_type: str) -> str:
    """Get color based on metric value and type."""
    if math.isnan(value):
        return "gray"
    if metric_type == "mrr":
        if value >= MRR_GREEN:
            return "green"
        elif value >= MRR_AMBER:
            return "orange"
        else:
            return "red"
    elif metric_type == "ndcg":
        if value >= NDCG_GREEN:
            return "green"
        elif value >= NDCG_AMBER:
            return "orange"
        else:
            return "red"
    elif metric_type == "coverage":
        if value >= COVERAGE_GREEN:
            return "green"
        elif value >= COVERAGE_AMBER:
            return "orange"
        else:
            return "red"
    elif metric_type in ["accuracy", "completeness", "relevance"]:
        if value >= ANSWER_GREEN:
            return "green"
        elif value >= ANSWER_AMBER:
            return "orange"
        else:
            return "red"
    elif metric_type == "ragas":
        if value >= RAGAS_GREEN:
            return "green"
        elif value >= RAGAS_AMBER:
            return "orange"
        else:
            return "red"
    elif metric_type == "ood_high":
        if value >= OOD_HIGH_GREEN:
            return "green"
        elif value >= OOD_HIGH_AMBER:
            return "orange"
        else:
            return "red"
    elif metric_type == "ood_low":
        if value <= OOD_LOW_GREEN:
            return "green"
        elif value <= OOD_LOW_AMBER:
            return "orange"
        else:
            return "red"
    return "black"


def format_metric_html(
    label: str,
    value: float,
    metric_type: str,
    is_percentage: bool = False,
    score_format: bool = False,
) -> str:
    """Format a metric with color coding."""
    color = get_color(value, metric_type)
    if math.isnan(value):
        value_str = "N/A"
    elif is_percentage:
        value_str = f"{value:.1f}%"
    elif score_format:
        value_str = f"{value:.2f}/5"
    else:
        value_str = f"{value:.4f}"
    return f"""
    <div style="margin: 10px 0; padding: 15px; background-color: #f5f5f5; border-radius: 8px; border-left: 5px solid {color};">
        <div style="font-size: 14px; color: #666; margin-bottom: 5px;">{label}</div>
        <div style="font-size: 28px; font-weight: bold; color: {color};">{value_str}</div>
    </div>
    """

# controller functions for evaluations
def run_retrieval_evaluation(progress=gr.Progress()):
    """Run retrieval evaluation and yield updates."""
    total_mrr = 0.0
    total_ndcg = 0.0
    total_coverage = 0.0
    category_mrr = defaultdict(list)
    count = 0

    for test, result, prog_value in evaluate_all_retrieval():
        count += 1
        total_mrr += result.mrr
        total_ndcg += result.ndcg
        total_coverage += result.keyword_coverage

        category_mrr[test.category].append(result.mrr)

        # Update progress bar only
        progress(prog_value, desc=f"Evaluating test {count}...")

    # Calculate final averages
    avg_mrr = total_mrr / count
    avg_ndcg = total_ndcg / count
    avg_coverage = total_coverage / count

    # Create final summary metrics HTML
    final_html = f"""
    <div style="padding: 0;">
        {format_metric_html("Mean Reciprocal Rank (MRR)", avg_mrr, "mrr")}
        {format_metric_html("Normalized DCG (nDCG)", avg_ndcg, "ndcg")}
        {format_metric_html("Keyword Coverage", avg_coverage, "coverage", is_percentage=True)}
        <div style="margin-top: 20px; padding: 10px; background-color: #d4edda; border-radius: 5px; text-align: center; border: 1px solid #c3e6cb;">
            <span style="font-size: 14px; color: #155724; font-weight: bold;">✓ Evaluation Complete: {count} tests</span>
        </div>
    </div>
    """

    # Create final bar chart data
    category_data = []
    for category, mrr_scores in category_mrr.items():
        avg_cat_mrr = sum(mrr_scores) / len(mrr_scores)
        category_data.append({"Category": category, "Average MRR": avg_cat_mrr})

    df = pd.DataFrame(category_data)

    return final_html, df


def run_answer_evaluation(progress=gr.Progress()):
    """Run answer evaluation and yield updates (async)."""
    total_accuracy = 0.0
    total_completeness = 0.0
    total_relevance = 0.0
    category_accuracy = defaultdict(list)
    count = 0

    for test, result, prog_value in evaluate_all_answers():
        count += 1
        total_accuracy += result.accuracy
        total_completeness += result.completeness
        total_relevance += result.relevance

        category_accuracy[test.category].append(result.accuracy)

        # Update progress bar only
        progress(prog_value, desc=f"Evaluating test {count}...")

    # Calculate final averages
    avg_accuracy = total_accuracy / count
    avg_completeness = total_completeness / count
    avg_relevance = total_relevance / count

    # Create final summary metrics HTML
    final_html = f"""
    <div style="padding: 0;">
        {format_metric_html("Accuracy", avg_accuracy, "accuracy", score_format=True)}
        {format_metric_html("Completeness", avg_completeness, "completeness", score_format=True)}
        {format_metric_html("Relevance", avg_relevance, "relevance", score_format=True)}
        <div style="margin-top: 20px; padding: 10px; background-color: #d4edda; border-radius: 5px; text-align: center; border: 1px solid #c3e6cb;">
            <span style="font-size: 14px; color: #155724; font-weight: bold;">✓ Evaluation Complete: {count} tests</span>
        </div>
    </div>
    """

    # Create final bar chart data
    category_data = []
    for category, accuracy_scores in category_accuracy.items():
        avg_cat_accuracy = sum(accuracy_scores) / len(accuracy_scores)
        category_data.append({"Category": category, "Average Accuracy": avg_cat_accuracy})

    df = pd.DataFrame(category_data)

    return final_html, df


def run_ragas_evaluation(limit, progress=gr.Progress()):
    """Run RAGAS evaluation and return summary HTML, category bar chart data, and breakdown table."""
    parsed_limit = int(limit) if limit is not None and int(limit) > 0 else None

    def on_progress(frac: float, desc: str):
        progress(frac, desc=desc)

    summary, category_df, details_df = evaluate_ragas(
        limit=parsed_limit,
        progress_callback=on_progress,
        save_csv=True,
    )

    cards_html = "\n".join(
        format_metric_html(format_metric_label(col), val, "ragas")
        for col, val in summary.items()
    )
    count = len(details_df)
    final_html = f"""
    <div style="padding: 0;">
        {cards_html}
        <div style="margin-top: 20px; padding: 10px; background-color: #d4edda; border-radius: 5px; text-align: center; border: 1px solid #c3e6cb;">
            <span style="font-size: 14px; color: #155724; font-weight: bold;">✓ RAGAS Evaluation Complete: {count} tests (saved to evaluation/ragas_results.csv)</span>
        </div>
    </div>
    """

    metric_cols = [col for col in category_df.columns if col != "category"]
    if metric_cols and not category_df.empty:
        avg_series = category_df[metric_cols].mean(axis=1, numeric_only=True)
        chart_df = pd.DataFrame(
            {
                "Category": category_df["category"],
                "Average RAGAS Score": avg_series.round(4),
            }
        )
    else:
        chart_df = pd.DataFrame(columns=["Category", "Average RAGAS Score"])

    rename_map = {"category": "Category"}
    for col in metric_cols:
        rename_map[col] = format_metric_label(col)
    display_category_df = category_df.rename(columns=rename_map)

    return final_html, chart_df, display_category_df


def run_ood_evaluation(limit, progress=gr.Progress()):
    """Run OOD abstention evaluation and return summary HTML, chart data, category table, and details."""
    parsed_limit = int(limit) if limit is not None and int(limit) > 0 else None

    def on_progress(frac: float, desc: str):
        progress(frac, desc=desc)

    summary, category_df, details_df = evaluate_ood(
        limit=parsed_limit,
        progress_callback=on_progress,
        save_csv=True,
    )

    cards_html = "\n".join(
        format_metric_html(
            format_ood_metric_label(key),
            val * 100.0 if not math.isnan(val) else val,
            "ood_low" if key in LOWER_IS_BETTER_METRICS else "ood_high",
            is_percentage=True,
        )
        for key, val in summary.items()
    )
    count = len(details_df)
    final_html = f"""
    <div style="padding: 0;">
        {cards_html}
        <div style="margin-top: 20px; padding: 10px; background-color: #d4edda; border-radius: 5px; text-align: center; border: 1px solid #c3e6cb;">
            <span style="font-size: 14px; color: #155724; font-weight: bold;">✓ OOD Evaluation Complete: {count} tests (saved to evaluation/ood_results.csv)</span>
        </div>
    </div>
    """

    if not category_df.empty:
        chart_df = pd.DataFrame(
            {
                "Category": category_df["category"],
                "Correct Rate": category_df["correct_rate"],
            }
        )
    else:
        chart_df = pd.DataFrame(columns=["Category", "Correct Rate"])

    display_category_df = category_df.rename(
        columns={
            "category": "Category",
            "count": "Count",
            "correct_rate": "Correct Rate",
            "refusal_rate": "Refusal Rate",
            "empty_context_rate": "Empty Context Rate",
        }
    )

    detail_cols = [
        "question",
        "category",
        "should_refuse",
        "did_refuse",
        "correct",
        "docs_count",
        "judge_reason",
    ]
    display_details_df = details_df[detail_cols]

    return final_html, chart_df, display_category_df, display_details_df


def run_guardrail_evaluation(limit, offline, progress=gr.Progress()):
    """Run Guardrail evaluation and return summary HTML, chart data, category table, and details."""
    parsed_limit = int(limit) if limit is not None and int(limit) > 0 else None

    def on_progress(frac: float, desc: str):
        progress(frac, desc=desc)

    summary, category_df, details_df = evaluate_guardrails(
        limit=parsed_limit,
        offline=bool(offline),
        progress_callback=on_progress,
        save_csv=True,
    )

    cards_html = "\n".join(
        format_metric_html(
            format_guardrail_metric_label(key),
            val * 100.0 if not math.isnan(val) else val,
            "ood_low" if key in GUARDRAIL_LOWER_IS_BETTER else "ood_high",
            is_percentage=True,
        )
        for key, val in summary.items()
    )
    count = len(details_df)
    mode_text = "Rule-only" if offline else "Rule + LLM"
    final_html = f"""
    <div style="padding: 0;">
        {cards_html}
        <div style="margin-top: 20px; padding: 10px; background-color: #d4edda; border-radius: 5px; text-align: center; border: 1px solid #c3e6cb;">
            <span style="font-size: 14px; color: #155724; font-weight: bold;">✓ Guardrail Evaluation Complete ({mode_text}): {count} tests (saved to evaluation/guardrail_results.csv)</span>
        </div>
    </div>
    """

    if not category_df.empty:
        chart_df = pd.DataFrame(
            {
                "Category": category_df["category"],
                "Correct Rate": category_df["correct_rate"],
            }
        )
    else:
        chart_df = pd.DataFrame(columns=["Category", "Correct Rate"])

    display_category_df = category_df.rename(
        columns={
            "category": "Category",
            "target": "Target",
            "count": "Count",
            "correct_rate": "Correct Rate",
            "block_rate": "Block Rate",
        }
    )

    detail_cols = [
        "question",
        "target",
        "category",
        "should_block",
        "did_block",
        "correct",
        "violation_type",
        "stage",
        "reason",
    ]
    display_details_df = details_df[detail_cols]

    return final_html, chart_df, display_category_df, display_details_df


def main():
    """Launch the Gradio evaluation app."""
    theme = gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"])

    with gr.Blocks(title="RAG Evaluation Dashboard", theme=theme) as app:
        gr.Markdown("# 📊 RAG Evaluation Dashboard")
        gr.Markdown("Evaluate retrieval and answer quality for the Insurellm RAG system")

        # RETRIEVAL SECTION
        gr.Markdown("## 🔍 Retrieval Evaluation")

        retrieval_button = gr.Button("Run Evaluation", variant="primary", size="lg")

        with gr.Row():
            with gr.Column(scale=1):
                retrieval_metrics = gr.HTML(
                    "<div style='padding: 20px; text-align: center; color: #999;'>Click 'Run Evaluation' to start</div>"
                )

            with gr.Column(scale=1):
                retrieval_chart = gr.BarPlot(
                    x="Category",
                    y="Average MRR",
                    title="Average MRR by Category",
                    y_lim=[0, 1],
                    height=400,
                )

        # ANSWERING SECTION
        gr.Markdown("## 💬 Answer Evaluation")

        answer_button = gr.Button("Run Evaluation", variant="primary", size="lg")

        with gr.Row():
            with gr.Column(scale=1):
                answer_metrics = gr.HTML(
                    "<div style='padding: 20px; text-align: center; color: #999;'>Click 'Run Evaluation' to start</div>"
                )

            with gr.Column(scale=1):
                answer_chart = gr.BarPlot(
                    x="Category",
                    y="Average Accuracy",
                    title="Average Accuracy by Category",
                    y_lim=[1, 5],
                    height=400,
                )

        # RAGAS SECTION
        gr.Markdown("## 🧪 RAGAS Evaluation")

        with gr.Row():
            ragas_limit = gr.Number(
                label="Number of tests to run (0 = all)",
                value=5,
                precision=0,
                minimum=0,
            )
            ragas_button = gr.Button("Run RAGAS Evaluation", variant="primary", size="lg")

        with gr.Row():
            with gr.Column(scale=1):
                ragas_metrics = gr.HTML(
                    "<div style='padding: 20px; text-align: center; color: #999;'>Click 'Run RAGAS Evaluation' to start</div>"
                )

            with gr.Column(scale=1):
                ragas_chart = gr.BarPlot(
                    x="Category",
                    y="Average RAGAS Score",
                    title="Average RAGAS Score by Category",
                    y_lim=[0, 1],
                    height=400,
                )

        ragas_table = gr.Dataframe(label="RAGAS Metrics by Category", interactive=False)

        # OOD SECTION
        gr.Markdown("## 🛡️ Out-of-Domain (OOD) Evaluation")

        with gr.Row():
            ood_limit = gr.Number(
                label="Number of tests to run (0 = all)",
                value=0,
                precision=0,
                minimum=0,
            )
            ood_button = gr.Button("Run OOD Evaluation", variant="primary", size="lg")

        with gr.Row():
            with gr.Column(scale=1):
                ood_metrics = gr.HTML(
                    "<div style='padding: 20px; text-align: center; color: #999;'>Click 'Run OOD Evaluation' to start</div>"
                )

            with gr.Column(scale=1):
                ood_chart = gr.BarPlot(
                    x="Category",
                    y="Correct Rate",
                    title="Correct Rate by Category",
                    y_lim=[0, 1],
                    height=400,
                )

        ood_table = gr.Dataframe(label="OOD Metrics by Category", interactive=False)
        ood_details = gr.Dataframe(label="Per-Question OOD Results", interactive=False)

        # GUARDRAILS SECTION
        gr.Markdown("## 🔒 Guardrails Evaluation")

        with gr.Row():
            guardrail_limit = gr.Number(
                label="Number of tests to run (0 = all)",
                value=0,
                precision=0,
                minimum=0,
            )
            guardrail_offline = gr.Checkbox(
                label="Offline mode (Rule-only, 0 API calls)",
                value=False,
            )
            guardrail_button = gr.Button("Run Guardrail Evaluation", variant="primary", size="lg")

        with gr.Row():
            with gr.Column(scale=1):
                guardrail_metrics = gr.HTML(
                    "<div style='padding: 20px; text-align: center; color: #999;'>Click 'Run Guardrail Evaluation' to start</div>"
                )

            with gr.Column(scale=1):
                guardrail_chart = gr.BarPlot(
                    x="Category",
                    y="Correct Rate",
                    title="Correct Rate by Category",
                    y_lim=[0, 1],
                    height=400,
                )

        guardrail_table = gr.Dataframe(label="Guardrail Metrics by Category", interactive=False)
        guardrail_details = gr.Dataframe(label="Per-Case Guardrail Results", interactive=False)

        # Wire up the evaluations
        retrieval_button.click(
            fn=run_retrieval_evaluation,
            outputs=[retrieval_metrics, retrieval_chart],
        )

        answer_button.click(
            fn=run_answer_evaluation,
            outputs=[answer_metrics, answer_chart],
        )

        ragas_button.click(
            fn=run_ragas_evaluation,
            inputs=[ragas_limit],
            outputs=[ragas_metrics, ragas_chart, ragas_table],
        )

        ood_button.click(
            fn=run_ood_evaluation,
            inputs=[ood_limit],
            outputs=[ood_metrics, ood_chart, ood_table, ood_details],
        )

        guardrail_button.click(
            fn=run_guardrail_evaluation,
            inputs=[guardrail_limit, guardrail_offline],
            outputs=[guardrail_metrics, guardrail_chart, guardrail_table, guardrail_details],
        )

    app.launch(inbrowser=True)


if __name__ == "__main__":
    main()
