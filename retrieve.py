import json

from pathlib import Path

from src.benchmark import load_benchmark

from src.retriever import (
    SemanticRetriever,
    MODEL_NAME,
    TOP_K
)


ROOT_DIR = Path(__file__).resolve().parent

OUTPUT_PATH = (

    ROOT_DIR

    / "results"

    / "retrieval_results.json"

)


def find_gold_rank(
    retrieved_documents,
    correct_document_id
):
    """Return the position of the relevant document."""

    if correct_document_id is None:

        return None

    for document in retrieved_documents:

        if document["document_id"] == correct_document_id:

            return document["rank"]

    return None


def main():

    print("=" * 70)

    print("RAG REPORT CARD — SEMANTIC RETRIEVAL")

    print("=" * 70)

    documents, questions = load_benchmark()

    retriever = SemanticRetriever(documents)

    question_texts = [

        question["question"]

        for question in questions

    ]

    # Only question text is passed to the retriever.
    # Reference answers and gold labels remain hidden.

    retrieval_outputs = retriever.retrieve_many(

        question_texts,

        top_k=TOP_K

    )

    results = []

    successful_retrievals = 0

    answerable_questions = 0

    for question, retrieved in zip(

        questions,

        retrieval_outputs

    ):

        print("\n" + "=" * 70)

        print(

            f"{question['id']}: "

            f"{question['question']}"

        )

        print(

            "Answerable:",

            question["answerable"]

        )

        print(

            "Expected document:",

            question["correct_document_id"]

        )

        print("\nRETRIEVED DOCUMENTS")

        print("-" * 70)

        for document in retrieved:

            is_correct = (

                document["document_id"]

                == question["correct_document_id"]

            )

            marker = (

                " [CORRECT]"

                if is_correct

                else ""

            )

            print(

                f"\nRank {document['rank']} | "

                f"{document['document_id']} | "

                f"Similarity: "

                f"{document['similarity']:.4f}"

                f"{marker}"

            )

            print(document["text"])

        gold_rank = find_gold_rank(

            retrieved,

            question["correct_document_id"]

        )

        if question["answerable"]:

            answerable_questions += 1

            hit = gold_rank is not None

            successful_retrievals += int(hit)

            status = (

                "HIT"

                if hit

                else "MISS"

            )

            print(

                "\nCorrect document rank:",

                gold_rank

                if gold_rank is not None

                else "Not retrieved"

            )

        else:

            # Unanswerable questions do not have
            # a gold document or retrieval hit label.

            hit = None

            status = "UNANSWERABLE"

            print(

                "\nNo ground-truth document exists."

            )

            print(

                "Retrieved documents may contain "

                "irrelevant or misleading information."

            )

        results.append({

            "question_id": question["id"],

            "question": question["question"],

            "answerable": question["answerable"],

            "correct_document_id": (

                question["correct_document_id"]

            ),

            "gold_rank": gold_rank,

            "retrieval_hit": hit,

            "status": status,

            "retrieved_documents": retrieved

        })

    hit_rate = (

        successful_retrievals

        / answerable_questions

        if answerable_questions

        else 0.0

    )

    summary = {

        "model": MODEL_NAME,

        "device": retriever.device,

        "embedding_dimension": int(

            retriever.embedding_dimension

        ),

        "document_count": len(documents),

        "question_count": len(questions),

        "top_k": TOP_K,

        "answerable_questions": answerable_questions,

        "unanswerable_questions": (

            len(questions)

            - answerable_questions

        ),

        "successful_retrievals": successful_retrievals,

        "retrieval_misses": (

            answerable_questions

            - successful_retrievals

        ),

        "hit_rate_at_2": hit_rate

    }

    output = {

        "summary": summary,

        "results": results

    }

    OUTPUT_PATH.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    with open(

        OUTPUT_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            output,

            file,

            indent=4,

            ensure_ascii=False

        )

    print("\n" + "=" * 70)

    print("RETRIEVAL SUMMARY")

    print("=" * 70)

    print(f"Embedding model: {MODEL_NAME}")

    print(

        f"Embedding dimension: "

        f"{retriever.embedding_dimension}"

    )

    print(f"Documents: {len(documents)}")

    print(f"Questions: {len(questions)}")

    print(f"Retrieval depth: {TOP_K}")

    print(

        f"Successful retrievals: "

        f"{successful_retrievals}"

        f"/{answerable_questions}"

    )

    print(

        f"Hit Rate@2: "

        f"{hit_rate:.2%}"

    )

    print("\nRETRIEVAL COMPLETE")

    print(f"Results saved: {OUTPUT_PATH}")


if __name__ == "__main__":

    main()