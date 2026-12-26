import json
import re
import unicodedata

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"

DOCUMENTS_PATH = DATA_DIR / "documents.json"
QUESTIONS_PATH = DATA_DIR / "questions.json"


def normalize_text(text):
    """Normalize Unicode, whitespace and letter casing."""

    text = unicodedata.normalize("NFKC", text)

    return " ".join(
        text.casefold().split()
    )


def contains_keyword(text, keyword):
    """Match a complete keyword or phrase."""

    if not keyword:
        return False

    text = normalize_text(text)
    keyword = normalize_text(keyword)

    pattern = (
        r"(?<!\w)"
        + re.escape(keyword)
        + r"(?!\w)"
    )

    return bool(
        re.search(pattern, text)
    )


def load_json(path):
    """Load a JSON dataset."""

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def validate_benchmark(documents, questions):
    """Verify benchmark structure and reference evidence."""

    if not isinstance(documents, list):
        raise ValueError(
            "Documents must be a list."
        )

    if not isinstance(questions, list):
        raise ValueError(
            "Questions must be a list."
        )

    if len(documents) != 8:
        raise ValueError(
            "Exactly eight documents are required."
        )

    if len(questions) != 8:
        raise ValueError(
            "Exactly eight questions are required."
        )

    document_lookup = {}

    # Validate every document.

    for document in documents:

        document_id = document["id"]
        document_text = document["text"]

        if document_id in document_lookup:
            raise ValueError(
                f"Duplicate document ID: {document_id}"
            )

        if not document_text.strip():
            raise ValueError(
                f"Empty document: {document_id}"
            )

        document_lookup[document_id] = document_text

    question_ids = set()

    answerable_count = 0
    unanswerable_count = 0

    # Validate every evaluation question.

    for question in questions:

        question_id = question["id"]

        if question_id in question_ids:
            raise ValueError(
                f"Duplicate question ID: {question_id}"
            )

        question_ids.add(question_id)

        if not question["question"].strip():
            raise ValueError(
                f"Empty question: {question_id}"
            )

        if not question["reference_answer"].strip():
            raise ValueError(
                f"Empty reference answer: {question_id}"
            )

        if type(question["answerable"]) is not bool:
            raise ValueError(
                f"Invalid answerability label: {question_id}"
            )

        if question["answerable"]:

            answerable_count += 1

            gold_id = question["correct_document_id"]

            keyword = question["expected_keyword"]

            # Confirm that the correct document exists.

            if gold_id not in document_lookup:
                raise ValueError(
                    f"Invalid gold document: {question_id}"
                )

            if not keyword:
                raise ValueError(
                    f"Missing expected keyword: {question_id}"
                )

            # Confirm that the expected fact appears
            # in the ground-truth document.

            if not contains_keyword(
                document_lookup[gold_id],
                keyword
            ):

                raise ValueError(
                    f"Keyword not found in gold document: "
                    f"{question_id}"
                )

            if not contains_keyword(
                question["reference_answer"],
                keyword
            ):

                raise ValueError(
                    f"Keyword not found in reference answer: "
                    f"{question_id}"
                )

        else:

            unanswerable_count += 1

            # Unanswerable questions must not contain
            # a fabricated reference document or keyword.

            if question["correct_document_id"] is not None:
                raise ValueError(
                    f"Unexpected gold document: {question_id}"
                )

            if question["expected_keyword"] is not None:
                raise ValueError(
                    f"Unexpected keyword: {question_id}"
                )

            if normalize_text(
                question["reference_answer"]
            ).rstrip(".!?") != "i don't know":

                raise ValueError(
                    f"Invalid abstention answer: {question_id}"
                )

    if answerable_count != 6:
        raise ValueError(
            "Exactly six answerable questions are required."
        )

    if unanswerable_count != 2:
        raise ValueError(
            "Exactly two unanswerable questions are required."
        )

    return {
        "documents": len(documents),
        "questions": len(questions),
        "answerable": answerable_count,
        "unanswerable": unanswerable_count
    }


def load_benchmark():
    """Load and validate both benchmark datasets."""

    documents = load_json(DOCUMENTS_PATH)

    questions = load_json(QUESTIONS_PATH)

    validate_benchmark(
        documents,
        questions
    )

    return documents, questions