import argparse
import json
import time

from pathlib import Path

from src.benchmark import load_benchmark

from src.retrieval_store import (
    load_retrieval_results
)

from src.generator import (

    AnswerGenerator,

    MODEL_NAME,

    MAX_NEW_TOKENS,

    SYSTEM_PROMPT,

    CLOSED_BOOK,

    RAG
)


ROOT_DIR = Path(__file__).resolve().parent

OUTPUT_ROOT = (

    ROOT_DIR

    / "results"

    / "base_generation"

)


def save_json(path, payload):
    """Save experiment results."""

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

            payload,

            file,

            indent=4,

            ensure_ascii=False

        )


def generate_timed(
    generator,
    question,
    mode,
    documents=None
):
    """Generate an answer and record its inference time."""

    start = time.perf_counter()

    answer = generator.generate(

        question=question,

        mode=mode,

        documents=documents,

        max_new_tokens=MAX_NEW_TOKENS

    )

    elapsed = time.perf_counter() - start

    return {

        "answer": answer,

        "generation_seconds": elapsed

    }


def main():

    parser = argparse.ArgumentParser(

        description=(
            "Compare closed-book and RAG generation."
        )

    )

    parser.add_argument(

        "--smoke-test",

        action="store_true",

        help="Evaluate one answerable and one unanswerable question."

    )

    parser.add_argument(

        "--device",

        choices=["auto", "cpu", "cuda"],

        default="auto"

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

    print("=" * 70)

    print("RAG REPORT CARD — ANSWER GENERATION")

    print("=" * 70)

    print(f"Experiment mode: {experiment_mode}")

    documents, questions = load_benchmark()

    retrieval_lookup = load_retrieval_results(

        documents,

        questions

    )

    # Smoke test:
    # Q01 is answerable, while Q07 is unanswerable.

    if args.smoke_test:

        questions = [

            question

            for question in questions

            if question["id"] in {"Q01", "Q07"}

        ]

    generator = AnswerGenerator(

        device=args.device

    )

    results = []

    experiment_start = time.perf_counter()

    for index, question in enumerate(

        questions,

        start=1

    ):

        question_id = question["id"]

        question_text = question["question"]

        retrieved = retrieval_lookup[
            question_id
        ]

        print("\n" + "=" * 70)

        print(

            f"Question {index}/{len(questions)}"

        )

        print(

            f"{question_id}: {question_text}"

        )

        print("-" * 70)

        print(

            f"Reference answer: "
            f"{question['reference_answer']}"

        )

        print("\nRETRIEVED CONTEXT")

        for document in retrieved:

            print(

                f"\nRank {document['rank']} | "

                f"{document['document_id']} | "

                f"Similarity: "

                f"{document['similarity']:.4f}"

            )

            print(document["text"])

        # Experiment 1:
        # The generator receives only the question.

        print("\nGenerating closed-book answer...")

        closed_book_result = generate_timed(

            generator=generator,

            question=question_text,

            mode=CLOSED_BOOK,

            documents=None

        )

        print("\nCLOSED-BOOK ANSWER")

        print(closed_book_result["answer"])

        print(

            f"Inference time: "

            f"{closed_book_result['generation_seconds']:.2f}s"

        )

        # Experiment 2:
        # The same model receives the retrieved context.

        print("\nGenerating RAG answer...")

        rag_result = generate_timed(

            generator=generator,

            question=question_text,

            mode=RAG,

            documents=retrieved

        )

        print("\nRAG ANSWER")

        print(rag_result["answer"])

        print(

            f"Inference time: "

            f"{rag_result['generation_seconds']:.2f}s"

        )

        # Keep the reference labels separate from
        # model inputs. They are used only for evaluation.

        results.append({

            "question_id": question_id,

            "question": question_text,

            "answerable": question["answerable"],

            "retrieved_documents": retrieved,

            "closed_book": closed_book_result,

            "rag": rag_result

        })

    total_duration = (

        time.perf_counter()

        - experiment_start

    )

    metadata = {

        "experiment_mode": experiment_mode,

        "model_variant": "base",

        "model": MODEL_NAME,

        "model_revision": generator.revision,

        "parameter_count": generator.parameter_count,

        "device": generator.device,

        "precision": str(generator.dtype),

        "retrieval_depth": 2,

        "decoding": "greedy",

        "max_new_tokens": MAX_NEW_TOKENS,

        "system_prompt": SYSTEM_PROMPT,

        "questions_evaluated": len(questions),

        "total_generations": len(questions) * 2,

        "total_generation_seconds": total_duration

    }

    output = {

        "metadata": metadata,

        "results": results

    }

    output_path = (

        output_dir

        / "answers.json"

    )

    save_json(

        output_path,

        output

    )

    print("\n" + "=" * 70)

    print("GENERATION SUMMARY")

    print("=" * 70)

    print(

        f"Model: {MODEL_NAME}"

    )

    print(

        f"Device: {generator.device}"

    )

    print(

        f"Questions evaluated: {len(questions)}"

    )

    print(

        f"Closed-book generations: {len(questions)}"

    )

    print(

        f"RAG generations: {len(questions)}"

    )

    print(

        f"Total generations: {len(questions) * 2}"

    )

    print(

        f"Elapsed time: {total_duration:.2f} seconds"

    )

    print("\nANSWER GENERATION COMPLETE")

    print(f"Results saved: {output_path}")


if __name__ == "__main__":

    main()