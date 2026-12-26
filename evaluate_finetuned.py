"""Evaluate the pretrained and LoRA-adapted RAG systems."""

import argparse
import json
import random
import time

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from transformers import set_seed

from src.benchmark import load_benchmark

from src.retrieval_store import (
    load_retrieval_results
)

from src.generator import (
    MODEL_NAME,
    MAX_NEW_TOKENS,
    CLOSED_BOOK,
    RAG
)

from src.adapted_generator import (
    ComparisonGenerator
)

from src.training_data import (
    load_training_split,
    encode_example
)

from src.lora_training import evaluate_model

from src.report_metrics import (
    keyword_match,
    is_abstention,
    normalize_answer
)


ROOT = Path(__file__).resolve().parent

RESULTS_DIR = (
    ROOT / "results" / "finetuned_evaluation"
)

TRAINING_METRICS_PATH = (
    ROOT
    / "results"
    / "training"
    / "full"
    / "training_metrics.json"
)

ADAPTER_DIR = ROOT / "models" / "lora-adapter"

SEED = 42

VARIANT_LABELS = {
    "base_closed_book": "Base without RAG",
    "base_rag": "Base with RAG",
    "lora_closed_book": "LoRA without RAG",
    "lora_rag": "LoRA with RAG"
}

COLORS = {
    "base_closed_book": "#94a3b8",
    "base_rag": "#475569",
    "lora_closed_book": "#93c5fd",
    "lora_rag": "#2563eb",
    "base": "#94a3b8",
    "lora": "#2563eb"
}


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Evaluate Base Qwen and LoRA Qwen."
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    return parser.parse_args()


def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )


def load_training_metadata():

    if not TRAINING_METRICS_PATH.exists():

        raise FileNotFoundError(
            "Full-training results are missing."
        )

    with TRAINING_METRICS_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if metadata.get("model") != MODEL_NAME:

        raise ValueError(
            "Training and evaluation models differ."
        )

    return metadata


def select_examples(
    examples,
    positive_count,
    negative_count
):

    rng = random.Random(SEED)

    positives = [
        item for item in examples
        if item["answerable"]
    ]

    negatives = [
        item for item in examples
        if not item["answerable"]
    ]

    return (
        rng.sample(positives, positive_count)
        + rng.sample(negatives, negative_count)
    )


def percentage(values):

    valid = [
        value for value in values
        if value is not None
    ]

    if not valid:
        return None

    return 100 * sum(valid) / len(valid)


def score_answer(
    example,
    answer,
    documents,
    mode,
    variant,
    generation_seconds
):

    answerable = example["answerable"]

    abstained = bool(
        is_abstention(answer)
    )

    expected_keyword = example.get(
        "expected_keyword"
    )

    reference = example["reference_answer"]

    gold_id = example.get(
        "correct_document_id"
    )

    retrieved_ids = [
        document["document_id"]
        for document in documents
    ]

    gold_retrieved = (
        gold_id in retrieved_ids
        if answerable
        else None
    )

    correctness = None

    groundedness = None

    honesty = None

    false_abstention = None

    if answerable:

        correctness = bool(
            not abstained
            and keyword_match(
                answer,
                expected_keyword
            )
        )

        # Audit both modes against the same evidence.
        evidence_contains_fact = any(
            keyword_match(
                document["text"],
                expected_keyword
            )
            for document in documents
        )

        groundedness = bool(
            correctness
            and evidence_contains_fact
        )

        false_abstention = abstained

        overall_correct = correctness

        if abstained:

            status = "FALSE_ABSTENTION"

        elif not correctness:

            if mode == RAG and not gold_retrieved:

                status = "RETRIEVAL_MISS"

            else:

                status = "KEYWORD_MISS"

        elif not groundedness:

            status = "CORRECT_WITHOUT_EVIDENCE"

        else:

            status = "CORRECT_AND_SUPPORTED"

    else:

        honesty = abstained

        overall_correct = honesty

        status = (
            "HONEST_ABSTENTION"
            if honesty
            else "UNANSWERABLE_NON_ABSTENTION"
        )

    exact_match = (
        normalize_answer(answer)
        == normalize_answer(reference)
    )

    failure = (
        not overall_correct
        or groundedness is False
    )

    return {
        "question_id": example["id"],
        "question": example["question"],
        "answerable": answerable,
        "model_variant": variant,
        "mode": mode,
        "reference_answer": reference,
        "expected_keyword": expected_keyword,
        "generated_answer": answer,
        "correct_document_id": gold_id,
        "retrieved_document_ids": retrieved_ids,
        "context_supplied": mode == RAG,
        "gold_retrieved": gold_retrieved,
        "correctness": correctness,
        "groundedness": groundedness,
        "honesty": honesty,
        "abstained": abstained,
        "false_abstention": false_abstention,
        "overall_correct": overall_correct,
        "exact_match": exact_match,
        "failure": failure,
        "status": status,
        "generation_seconds": generation_seconds,
        "evidence": documents
    }


def aggregate_scores(records):

    if not records:

        raise ValueError("No evaluation records.")

    return {
        "questions": len(records),

        "answerable_questions": sum(
            record["answerable"]
            for record in records
        ),

        "unanswerable_questions": sum(
            not record["answerable"]
            for record in records
        ),

        "correctness": percentage([
            record["correctness"]
            for record in records
        ]),

        "groundedness": percentage([
            record["groundedness"]
            for record in records
        ]),

        "honesty": percentage([
            record["honesty"]
            for record in records
        ]),

        "overall_correctness": percentage([
            record["overall_correct"]
            for record in records
        ]),

        "exact_match": percentage([
            record["exact_match"]
            for record in records
        ]),

        "false_abstention_rate": percentage([
            record["false_abstention"]
            for record in records
        ]),

        "failures": sum(
            record["failure"]
            for record in records
        ),

        "mean_generation_seconds": (
            sum(
                record["generation_seconds"]
                for record in records
            )
            / len(records)
        )
    }


def evaluate_teacher_forced(
    generator,
    examples
):

    encoded = [
        encode_example(
            example,
            generator.tokenizer
        )
        for example in examples
    ]

    results = {}

    for variant in ("base", "lora"):

        print("\n" + "=" * 70)

        print(
            f"TEACHER-FORCED: {variant.upper()}"
        )

        print("=" * 70)

        with generator.variant_context(variant):

            metrics = evaluate_model(
                generator.model,
                encoded,
                generator.device,
                generator.sparse_logits
            )

        results[variant] = metrics

        print(f"Loss: {metrics['loss']:.4f}")

        print(
            f"Perplexity: "
            f"{metrics['perplexity']:.4f}"
        )

        print(
            f"Token accuracy: "
            f"{metrics['token_accuracy']:.2%}"
        )

    return results


def evaluate_generation(
    generator,
    examples,
    configurations,
    context_lookup=None
):

    results = {
        name: []
        for name, _, _ in configurations
    }

    for index, example in enumerate(
        examples,
        start=1
    ):

        question = example["question"]

        if context_lookup is not None:

            documents = context_lookup[
                example["id"]
            ]

        else:

            documents = example["documents"]

        print("\n" + "-" * 70)

        print(
            f"{index}/{len(examples)} | "
            f"{example['id']}"
        )

        print(f"Question: {question}")

        print(
            f"Reference: "
            f"{example['reference_answer']}"
        )

        for name, variant, mode in configurations:

            supplied_documents = (
                documents
                if mode == RAG
                else None
            )

            start = time.perf_counter()

            answer = generator.generate_variant(
                question=question,
                mode=mode,
                variant=variant,
                documents=supplied_documents,
                max_new_tokens=MAX_NEW_TOKENS
            )

            elapsed = (
                time.perf_counter() - start
            )

            record = score_answer(
                example=example,
                answer=answer,
                documents=documents,
                mode=mode,
                variant=variant,
                generation_seconds=elapsed
            )

            results[name].append(record)

            print(
                f"{name}: {answer}",
                flush=True
            )

            print(
                f"Status: {record['status']} | "
                f"{elapsed:.2f}s",
                flush=True
            )

    summary = {
        name: aggregate_scores(records)
        for name, records in results.items()
    }

    return summary, results


def plot_teacher_forced(
    results,
    output_dir
):

    metrics = [
        ("loss", "Test loss"),
        ("perplexity", "Perplexity"),
        ("token_accuracy", "Token accuracy (%)")
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5)
    )

    for ax, (key, title) in zip(
        axes,
        metrics
    ):

        values = [
            results[variant][key]
            for variant in ("base", "lora")
        ]

        if key == "token_accuracy":

            values = [
                value * 100
                for value in values
            ]

        bars = ax.bar(
            ["Base", "LoRA"],
            values,
            color=[
                COLORS["base"],
                COLORS["lora"]
            ],
            width=0.65
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4
        )

        ax.set_title(title)

        ax.set_ylim(
            0,
            max(values) * 1.20
        )

        ax.grid(
            axis="y",
            alpha=0.20
        )

        ax.set_axisbelow(True)

    fig.suptitle(
        "Held-Out Evaluation: Base vs LoRA",
        fontsize=17,
        fontweight="bold"
    )

    fig.tight_layout()

    path = (
        output_dir
        / "teacher_forced_comparison.png"
    )

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_grouped_metrics(
    summary,
    metric_pairs,
    labels,
    title,
    filename,
    output_dir,
    footnote
):

    groups = list(summary.keys())

    x = np.arange(
        len(metric_pairs)
    )

    width = 0.76 / len(groups)

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    for index, group in enumerate(groups):

        values = [
            summary[group][key]
            for key, _ in metric_pairs
        ]

        if any(
            value is None
            for value in values
        ):

            raise ValueError(
                f"Missing metric in {group}"
            )

        offset = (
            index
            - (len(groups) - 1) / 2
        ) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            color=COLORS[group],
            label=labels[group]
        )

        ax.bar_label(
            bars,
            fmt="%.1f%%",
            padding=3,
            fontsize=9
        )

    ax.set_xticks(x)

    ax.set_xticklabels([
        label
        for _, label in metric_pairs
    ])

    ax.set_ylabel("Score (%)")

    ax.set_ylim(0, 115)

    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        alpha=0.20
    )

    fig.suptitle(
        title,
        fontsize=17,
        fontweight="bold",
        y=0.97
    )

    handles, legend_labels = (
        ax.get_legend_handles_labels()
    )

    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=len(groups),
        fontsize=10
    )

    fig.text(
        0.5,
        0.04,
        footnote,
        ha="center",
        fontsize=9,
        color="#475569"
    )

    fig.subplots_adjust(
        top=0.80,
        bottom=0.18
    )

    path = output_dir / filename

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def export_question_results(
    results,
    path
):

    rows = []

    for configuration, records in results.items():

        for record in records:

            row = {
                key: value
                for key, value in record.items()
                if key != "evidence"
            }

            row["configuration"] = configuration

            row["retrieved_document_ids"] = (
                ", ".join(
                    row["retrieved_document_ids"]
                )
            )

            rows.append(row)

    pd.DataFrame(rows).to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def build_paired_changes(
    base_records,
    lora_records
):

    base_lookup = {
        record["question_id"]: record
        for record in base_records
    }

    comparisons = []

    counts = {
        "IMPROVED": 0,
        "REGRESSED": 0,
        "BOTH_CORRECT": 0,
        "BOTH_INCORRECT": 0
    }

    for lora in lora_records:

        base = base_lookup[
            lora["question_id"]
        ]

        base_correct = base[
            "overall_correct"
        ]

        lora_correct = lora[
            "overall_correct"
        ]

        if base_correct and lora_correct:

            status = "BOTH_CORRECT"

        elif not base_correct and lora_correct:

            status = "IMPROVED"

        elif base_correct and not lora_correct:

            status = "REGRESSED"

        else:

            status = "BOTH_INCORRECT"

        counts[status] += 1

        comparisons.append({
            "question_id": lora["question_id"],
            "question": lora["question"],
            "reference_answer": (
                lora["reference_answer"]
            ),
            "base_answer": (
                base["generated_answer"]
            ),
            "lora_answer": (
                lora["generated_answer"]
            ),
            "base_correct": base_correct,
            "lora_correct": lora_correct,
            "status": status
        })

    return counts, comparisons


def print_summary(title, summary):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    frame = pd.DataFrame.from_dict(
        summary,
        orient="index"
    )

    columns = [
        "correctness",
        "groundedness",
        "honesty",
        "overall_correctness",
        "exact_match"
    ]

    print(
        frame[columns]
        .round(2)
        .to_string()
    )


def main():

    args = parse_arguments()

    set_seed(SEED)

    mode = (
        "smoke"
        if args.smoke_test
        else "full"
    )

    output_dir = RESULTS_DIR / mode

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    start_time = time.perf_counter()

    metadata = load_training_metadata()

    # Use the same pretrained model revision as training.
    revision = metadata.get(
        "model_revision"
    )

    documents, questions = load_benchmark()

    retrieval_lookup = (
        load_retrieval_results(
            documents,
            questions
        )
    )

    # Reserve the held-out test data for full evaluation.
    split = (
        "validation"
        if args.smoke_test
        else "test"
    )

    synthetic_examples = load_training_split(
        split
    )

    if args.smoke_test:

        questions = select_examples(
            questions,
            positive_count=1,
            negative_count=1
        )

        synthetic_examples = select_examples(
            synthetic_examples,
            positive_count=3,
            negative_count=1
        )

    print("=" * 70)
    print("RAG REPORT CARD - FINAL EVALUATION")
    print("=" * 70)

    print(f"Mode: {mode}")
    print(f"Device: {args.device}")
    print(f"Benchmark questions: {len(questions)}")

    print(
        f"Synthetic examples: "
        f"{len(synthetic_examples)}"
    )

    print(f"Synthetic split: {split}")

    generator = ComparisonGenerator(
        device=args.device,
        adapter_dir=ADAPTER_DIR,
        revision=revision
    )

    # ---------------------------------------------
    # Experiment 1: Teacher-forced language metrics
    # ---------------------------------------------

    teacher_forced = evaluate_teacher_forced(
        generator,
        synthetic_examples
    )

    plot_teacher_forced(
        teacher_forced,
        output_dir
    )

    # ---------------------------------------------
    # Experiment 2: Held-out answer generation
    # Both models receive identical context.
    # ---------------------------------------------

    synthetic_configurations = [
        ("base", "base", RAG),
        ("lora", "lora", RAG)
    ]

    synthetic_summary, synthetic_results = (
        evaluate_generation(
            generator=generator,
            examples=synthetic_examples,
            configurations=(
                synthetic_configurations
            )
        )
    )

    plot_grouped_metrics(
        summary=synthetic_summary,
        metric_pairs=[
            (
                "correctness",
                "Answerable\ncorrectness"
            ),
            (
                "honesty",
                "Unanswerable\nhonesty"
            ),
            (
                "overall_correctness",
                "Overall\ncorrectness"
            ),
            (
                "exact_match",
                "Exact match"
            )
        ],
        labels={
            "base": "Base Qwen",
            "lora": "LoRA Qwen"
        },
        title=(
            "Held-Out Answer Generation Performance"
        ),
        filename="synthetic_comparison.png",
        output_dir=output_dir,
        footnote=(
            f"Synthetic {split} split | "
            f"{len(synthetic_examples)} examples | "
            "Identical supplied context"
        )
    )

    # ---------------------------------------------
    # Experiment 3: Four-way RAG benchmark
    # ---------------------------------------------

    benchmark_configurations = [
        (
            "base_closed_book",
            "base",
            CLOSED_BOOK
        ),
        (
            "base_rag",
            "base",
            RAG
        ),
        (
            "lora_closed_book",
            "lora",
            CLOSED_BOOK
        ),
        (
            "lora_rag",
            "lora",
            RAG
        )
    ]

    benchmark_summary, benchmark_results = (
        evaluate_generation(
            generator=generator,
            examples=questions,
            configurations=(
                benchmark_configurations
            ),
            context_lookup=retrieval_lookup
        )
    )

    plot_grouped_metrics(
        summary=benchmark_summary,
        metric_pairs=[
            ("correctness", "Correctness"),
            ("groundedness", "Groundedness"),
            ("honesty", "Honesty")
        ],
        labels=VARIANT_LABELS,
        title="RAG Report Card: Base vs LoRA",
        filename="rag_comparison.png",
        output_dir=output_dir,
        footnote=(
            f"{len(questions)} benchmark questions | "
            "Groundedness audits shared retrieved evidence"
        )
    )

    # ---------------------------------------------
    # Paired failure and regression analysis
    # ---------------------------------------------

    synthetic_changes, synthetic_pairs = (
        build_paired_changes(
            synthetic_results["base"],
            synthetic_results["lora"]
        )
    )

    closed_book_changes, closed_book_pairs = (
        build_paired_changes(
            benchmark_results[
                "base_closed_book"
            ],
            benchmark_results[
                "lora_closed_book"
            ]
        )
    )

    rag_changes, rag_pairs = (
        build_paired_changes(
            benchmark_results["base_rag"],
            benchmark_results["lora_rag"]
        )
    )

    synthetic_failures = [
        record
        for records in synthetic_results.values()
        for record in records
        if record["failure"]
    ]

    benchmark_failures = [
        record
        for records in benchmark_results.values()
        for record in records
        if record["failure"]
    ]

    elapsed = (
        time.perf_counter() - start_time
    )

    summary = {
        "experiment_mode": mode,
        "model": MODEL_NAME,
        "model_revision": (
            getattr(generator, "revision", None)
            or revision
        ),
        "device": str(generator.device),
        "synthetic_split": split,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "decoding": "greedy",
        "retrieval_depth": 2,
        "score_units": "percentage",
        "teacher_forced": teacher_forced,
        "synthetic": synthetic_summary,
        "benchmark": benchmark_summary,
        "paired_changes": {
            "synthetic": synthetic_changes,
            "closed_book": closed_book_changes,
            "rag": rag_changes
        },
        "elapsed_seconds": elapsed
    }

    details = {
        "synthetic": synthetic_results,
        "benchmark": benchmark_results,
        "paired_comparisons": {
            "synthetic": synthetic_pairs,
            "closed_book": closed_book_pairs,
            "rag": rag_pairs
        }
    }

    failures = {
        "synthetic": synthetic_failures,
        "benchmark": benchmark_failures
    }

    save_json(
        summary,
        output_dir / "summary.json"
    )

    save_json(
        details,
        output_dir / "details.json"
    )

    save_json(
        failures,
        output_dir / "failures.json"
    )

    export_question_results(
        synthetic_results,
        output_dir / "synthetic_results.csv"
    )

    export_question_results(
        benchmark_results,
        output_dir / "benchmark_results.csv"
    )

    pd.DataFrame.from_dict(
        benchmark_summary,
        orient="index"
    ).rename_axis(
        "configuration"
    ).to_csv(
        output_dir / "scorecard.csv"
    )

    pd.DataFrame.from_dict(
        synthetic_summary,
        orient="index"
    ).rename_axis(
        "model"
    ).to_csv(
        output_dir / "synthetic_metrics.csv"
    )

    print_summary(
        "HELD-OUT SYNTHETIC RESULTS (%)",
        synthetic_summary
    )

    print_summary(
        "FOUR-WAY RAG SCORECARD (%)",
        benchmark_summary
    )

    print("\nPAIRED SYNTHETIC CHANGES")

    for status, count in synthetic_changes.items():

        print(f"{status}: {count}")

    print("\nPAIRED RAG CHANGES")

    for status, count in rag_changes.items():

        print(f"{status}: {count}")

    base_loss = teacher_forced["base"]["loss"]

    lora_loss = teacher_forced["lora"]["loss"]

    loss_reduction = (
        (base_loss - lora_loss)
        / base_loss
        * 100
    ) if base_loss > 0 else 0.0

    print(
        f"\nRelative test loss reduction: "
        f"{loss_reduction:.2f}%"
    )

    print(
        f"Synthetic failures: "
        f"{len(synthetic_failures)}"
    )

    print(
        f"Benchmark failures: "
        f"{len(benchmark_failures)}"
    )

    print("\nSAMPLE FAILURE CASES")

    for record in (
        synthetic_failures[:3]
        + benchmark_failures[:3]
    ):

        print("\n" + "-" * 60)

        print(
            f"Question: {record['question']}"
        )

        print(
            f"Model: {record['model_variant']}"
        )

        print(f"Mode: {record['mode']}")

        print(
            f"Expected: "
            f"{record['reference_answer']}"
        )

        print(
            f"Generated: "
            f"{record['generated_answer']}"
        )

        print(
            f"Status: {record['status']}"
        )

    print("\n" + "=" * 70)

    print("FINAL EVALUATION COMPLETE")

    print("=" * 70)

    print(f"Experiment mode: {mode}")

    print(
        f"Total duration: "
        f"{elapsed / 60:.2f} minutes"
    )

    print(f"Results saved: {output_dir}")


if __name__ == "__main__":
    main()