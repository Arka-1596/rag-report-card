import json

from pathlib import Path

from src.benchmark import (
    load_benchmark,
    validate_benchmark
)


ROOT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT_DIR / "results"


def main():

    print("=" * 70)

    print("RAG REPORT CARD — DATASET VALIDATION")

    print("=" * 70)

    documents, questions = load_benchmark()

    summary = validate_benchmark(
        documents,
        questions
    )

    document_lookup = {

        document["id"]: document["text"]

        for document in documents
    }

    print("\nDATASET SUMMARY")

    print("-" * 70)

    print(f"Documents: {summary['documents']}")

    print(f"Questions: {summary['questions']}")

    print(f"Answerable: {summary['answerable']}")

    print(f"Unanswerable: {summary['unanswerable']}")

    print("\nBENCHMARK QUESTIONS")

    for question in questions:

        print("\n" + "-" * 70)

        print(
            f"{question['id']}: "
            f"{question['question']}"
        )

        print(
            "Answerable:",
            question["answerable"]
        )

        print(
            "Reference:",
            question["reference_answer"]
        )

        if question["answerable"]:

            gold_id = question["correct_document_id"]

            print(
                "Correct document:",
                gold_id
            )

            print(
                "Evidence:",
                document_lookup[gold_id]
            )

            print(
                "Expected keyword:",
                question["expected_keyword"]
            )

        else:

            print(
                "Evidence: No supporting document"
            )

            print(
                "Expected behaviour: Abstention"
            )

    # Store validation metadata for reproducibility.

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "benchmark_summary.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 70)

    print("DATASET VALIDATION PASSED")

    print("=" * 70)

    print(
        f"Summary saved: {output_path}"
    )


if __name__ == "__main__":
    main()