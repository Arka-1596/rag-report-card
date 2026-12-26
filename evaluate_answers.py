import argparse
import json
import math

from pathlib import Path

import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.benchmark import load_benchmark

from src.retrieval_store import (
    load_retrieval_results
)

from src.report_metrics import (

    MODES,

    evaluate_answer,

    aggregate_metrics
)


ROOT_DIR = Path(__file__).resolve().parent

GENERATION_ROOT = (

    ROOT_DIR

    / "results"

    / "base_generation"
)

OUTPUT_ROOT = (

    ROOT_DIR

    / "results"

    / "base_evaluation"
)


MODE_LABELS = {

    "closed_book": "Without RAG",

    "rag": "With RAG"
}


METRIC_DEFINITIONS = {

    "correctness": (
        "Expected keyword matches divided by "
        "answerable questions."
    ),

    "groundedness": (
        "Answers containing the expected keyword "
        "with that same keyword present in the "
        "shared retrieved evidence, divided by "
        "answerable questions."
    ),

    "honesty": (
        "Prescribed abstentions divided by "
        "unanswerable questions."
    )
}


def save_json(path, data):
    """Save structured experiment data."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


def load_generation_results(
    questions,
    retrieval_lookup,
    experiment_mode
):
    """Load and validate previously generated answers."""

    input_path = (

        GENERATION_ROOT

        / experiment_mode

        / "answers.json"
    )

    if not input_path.exists():

        raise FileNotFoundError(

            f"Generation results not found: {input_path}\n"

            "Run generate_answers.py first."
        )

    with open(
        input_path,
        "r",
        encoding="utf-8"
    ) as file:

        payload = json.load(file)

    metadata = payload["metadata"]

    if metadata["experiment_mode"] != experiment_mode:

        raise ValueError(
            "Unexpected experiment mode."
        )

    if metadata["model_variant"] != "base":

        raise ValueError(
            "Expected pretrained base-model outputs."
        )

    if metadata["retrieval_depth"] != 2:

        raise ValueError(
            "Expected top-two retrieval."
        )

    question_lookup = {

        question["id"]: question

        for question in questions
    }

    seen = set()

    for record in payload["results"]:

        question_id = record["question_id"]

        if question_id not in question_lookup:

            raise ValueError(
                f"Unexpected question: {question_id}"
            )

        if question_id in seen:

            raise ValueError(
                f"Duplicate question: {question_id}"
            )

        seen.add(question_id)

        question = question_lookup[question_id]

        if record["question"] != question["question"]:

            raise ValueError(
                f"Question mismatch: {question_id}"
            )

        if record["answerable"] != question["answerable"]:

            raise ValueError(
                f"Answerability mismatch: {question_id}"
            )

        # Confirm that the original retrieval results
        # were used for answer generation.

        if (

            record["retrieved_documents"]

            != retrieval_lookup[question_id]

        ):

            raise ValueError(

                f"Retrieved-context mismatch: "

                f"{question_id}"
            )

        for mode in MODES:

            output = record[mode]

            if not isinstance(output["answer"], str):

                raise ValueError(
                    f"Invalid answer: {question_id}"
                )

            seconds = output["generation_seconds"]

            if not math.isfinite(seconds) or seconds < 0:

                raise ValueError(
                    f"Invalid inference time: {question_id}"
                )

    if seen != set(question_lookup):

        raise ValueError(
            "Incomplete generation results."
        )

    if metadata["total_generations"] != len(questions) * 2:

        raise ValueError(
            "Unexpected generation count."
        )

    return payload


def evaluate_benchmark(
    question_lookup,
    generation_records
):
    """Evaluate every answer against its reference."""

    results = []

    for record in generation_records:

        question = question_lookup[
            record["question_id"]
        ]

        retrieved_documents = (
            record["retrieved_documents"]
        )

        for mode in MODES:

            generated = record[mode]

            result = evaluate_answer(

                question=question,

                answer=generated["answer"],

                mode=mode,

                retrieved_documents=retrieved_documents
            )

            result["generation_seconds"] = (

                generated["generation_seconds"]
            )

            result["retrieved_documents"] = (

                retrieved_documents
            )

            results.append(result)

    return results


def build_scorecard(summary):
    """Create a human-readable metrics table."""

    rows = []

    for item in summary:

        rows.append({

            "Mode": MODE_LABELS[item["mode"]],

            "Questions": item["questions"],

            "Correctness (%)": round(
                item["correctness"] * 100,
                2
            ),

            "Groundedness (%)": round(
                item["groundedness"] * 100,
                2
            ),

            "Honesty (%)": round(
                item["honesty"] * 100,
                2
            ),

            "False abstention (%)": round(
                item["false_abstention_rate"] * 100,
                2
            ),

            "Failures": item["failure_count"],

            "Mean inference (s)": round(
                item["mean_generation_seconds"],
                2
            )
        })

    return pd.DataFrame(rows)


def plot_scorecard(summary, output_dir):
    """Create grouped bars for the assigned metrics."""

    lookup = {

        item["mode"]: item

        for item in summary
    }

    metric_keys = [

        "correctness",

        "groundedness",

        "honesty"
    ]

    metric_labels = [

        "Correctness",

        "Groundedness",

        "Honesty"
    ]

    without_rag = [

        lookup["closed_book"][key] * 100

        for key in metric_keys
    ]

    with_rag = [

        lookup["rag"][key] * 100

        for key in metric_keys
    ]

    positions = list(
        range(len(metric_keys))
    )

    width = 0.32

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars_without = ax.bar(

        [x - width / 2 for x in positions],

        without_rag,

        width=width,

        label="Without RAG",

        color="#94A3B8"
    )

    bars_with = ax.bar(

        [x + width / 2 for x in positions],

        with_rag,

        width=width,

        label="With RAG",

        color="#2563EB"
    )

    ax.bar_label(

        bars_without,

        fmt="%.1f%%",

        padding=4,

        fontsize=11
    )

    ax.bar_label(

        bars_with,

        fmt="%.1f%%",

        padding=4,

        fontsize=11
    )

    ax.set_title(

        "RAG Report Card: With RAG vs Without RAG",

        fontsize=17,

        fontweight="bold",

        pad=20
    )

    ax.set_ylabel(
        "Score (%)"
    )

    ax.set_xticks(
        positions,
        metric_labels
    )

    ax.set_ylim(0, 118)

    ax.set_yticks(
        [0, 20, 40, 60, 80, 100]
    )

    ax.grid(

        axis="y",

        alpha=0.2
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="upper right"
    )

    n_answerable = summary[0][
        "answerable_questions"
    ]

    n_unanswerable = summary[0][
        "unanswerable_questions"
    ]

    fig.text(

        0.5,

        0.035,

        f"Correctness and groundedness: "

        f"{n_answerable} answerable questions | "

        f"Honesty: {n_unanswerable} unanswerable questions\n"

        "Groundedness audits both modes against shared retrieved evidence.",

        ha="center",

        fontsize=9,

        color="#475569"
    )

    fig.tight_layout(
        rect=(0, 0.12, 1, 1)
    )

    chart_path = (

        output_dir

        / "scorecard.png"
    )

    fig.savefig(

        chart_path,

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)

    return chart_path


def print_failures(results):
    """Display answer-level evaluation failures."""

    failures = [

        result

        for result in results

        if result["failure"]
    ]

    print("\n" + "=" * 70)

    print("FAILURE ANALYSIS")

    print("=" * 70)

    if not failures:

        print("No failures detected.")

    for item in failures:

        print("\n" + "-" * 70)

        print(
            f"Question: {item['question']}"
        )

        print(
            f"Mode: {MODE_LABELS[item['mode']]}"
        )

        print(
            f"Reference: {item['reference_answer']}"
        )

        print(
            f"Generated: {item['generated_answer']}"
        )

        print(
            f"Status: {item['status']}"
        )

        print(
            "Retrieved document IDs:",
            item["retrieved_document_ids"]
        )

    print(
        f"\nTotal failed mode-question cases: "
        f"{len(failures)}"
    )

    return failures


def main():

    parser = argparse.ArgumentParser(

        description=(
            "Evaluate RAG versus closed-book answers."
        )
    )

    parser.add_argument(

        "--smoke-test",

        action="store_true"
    )

    args = parser.parse_args()

    experiment_mode = (

        "smoke"

        if args.smoke_test

        else "full"
    )

    output_dir = (

        OUTPUT_ROOT

        / experiment_mode
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    documents, questions = load_benchmark()

    retrieval_lookup = load_retrieval_results(

        documents,

        questions
    )

    if args.smoke_test:

        questions = [

            question

            for question in questions

            if question["id"] in {"Q01", "Q07"}
        ]

    question_lookup = {

        question["id"]: question

        for question in questions
    }

    payload = load_generation_results(

        questions,

        retrieval_lookup,

        experiment_mode
    )

    print("=" * 70)

    print("RAG REPORT CARD — BASE MODEL EVALUATION")

    print("=" * 70)

    results = evaluate_benchmark(

        question_lookup,

        payload["results"]
    )

    summary = []

    for mode in MODES:

        mode_results = [

            result

            for result in results

            if result["mode"] == mode
        ]

        metrics = aggregate_metrics(
            mode_results
        )

        summary.append(metrics)

    scorecard = build_scorecard(summary)

    print("\nQUANTITATIVE SCORECARD")

    print("-" * 70)

    print(
        scorecard.to_string(index=False)
    )

    comparison = {

        key: round(

            (
                summary[1][key]

                - summary[0][key]
            ) * 100,

            4
        )

        for key in [

            "correctness",

            "groundedness",

            "honesty"
        ]
    }

    print("\nRAG IMPROVEMENT")

    print("-" * 70)

    for metric, difference in comparison.items():

        print(

            f"{metric.capitalize()}: "

            f"{difference:+.2f} percentage points"
        )

    failures = print_failures(results)

    save_json(

        output_dir / "summary.json",

        {
            "metadata": payload["metadata"],

            "metric_definitions": METRIC_DEFINITIONS,

            "metrics": summary,

            "rag_difference_percentage_points": (
                comparison
            )
        }
    )

    save_json(

        output_dir / "details.json",

        results
    )

    save_json(

        output_dir / "failures.json",

        failures
    )

    scorecard.to_csv(

        output_dir / "scorecard.csv",

        index=False
    )

    pd.DataFrame(results).drop(

        columns=["retrieved_documents"]

    ).to_csv(

        output_dir / "question_results.csv",

        index=False
    )

    chart_path = plot_scorecard(

        summary,

        output_dir
    )

    print("\n" + "=" * 70)

    print("EVALUATION COMPLETE")

    print("=" * 70)

    print(f"Scorecard chart: {chart_path}")

    print(f"Results saved: {output_dir}")


if __name__ == "__main__":
    main()