import json
import math

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

RETRIEVAL_PATH = (
    ROOT_DIR / "results" / "retrieval_results.json"
)

TOP_K = 2

EXPECTED_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


def load_retrieval_results(documents, questions):
    """Load and validate saved retrieval results."""

    if not RETRIEVAL_PATH.exists():

        raise FileNotFoundError(
            "Retrieval results not found. "
            "Run python retrieve.py first."
        )

    with open(
        RETRIEVAL_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        payload = json.load(file)

    summary = payload["summary"]

    if summary["top_k"] != TOP_K:
        raise ValueError(
            "Expected exactly two retrieved documents."
        )

    if summary["model"] != EXPECTED_MODEL:
        raise ValueError(
            "Unexpected retrieval model."
        )

    document_lookup = {
        document["id"]: document["text"]
        for document in documents
    }

    question_lookup = {
        question["id"]: question["question"]
        for question in questions
    }

    retrieval_lookup = {}

    for result in payload["results"]:

        question_id = result["question_id"]

        if question_id not in question_lookup:
            raise ValueError(
                f"Unknown question: {question_id}"
            )

        if question_id in retrieval_lookup:
            raise ValueError(
                f"Duplicate result: {question_id}"
            )

        if result["question"] != question_lookup[question_id]:
            raise ValueError(
                f"Question text mismatch: {question_id}"
            )

        retrieved = result["retrieved_documents"]

        if len(retrieved) != TOP_K:
            raise ValueError(
                f"Invalid retrieval count: {question_id}"
            )

        seen_document_ids = set()

        for expected_rank, document in enumerate(
            retrieved,
            start=1
        ):

            document_id = document["document_id"]

            if document_id not in document_lookup:
                raise ValueError(
                    f"Unknown document: {document_id}"
                )

            if document_id in seen_document_ids:
                raise ValueError(
                    f"Duplicate retrieved document: "
                    f"{document_id}"
                )

            seen_document_ids.add(document_id)

            if document["text"] != document_lookup[document_id]:
                raise ValueError(
                    f"Document text mismatch: {document_id}"
                )

            if document["rank"] != expected_rank:
                raise ValueError(
                    f"Invalid document rank: {question_id}"
                )

            if not math.isfinite(document["similarity"]):
                raise ValueError(
                    f"Invalid similarity: {document_id}"
                )

        retrieval_lookup[question_id] = retrieved

    if set(retrieval_lookup) != set(question_lookup):
        raise ValueError(
            "Some benchmark questions are missing "
            "from the retrieval results."
        )

    return retrieval_lookup