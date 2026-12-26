import re

from statistics import mean

from src.benchmark import (
    normalize_text,
    contains_keyword
)


MODES = ("closed_book", "rag")


def normalize_answer(text):
    """Normalize answer text and common currency formats."""

    text = normalize_text(text)

    text = text.replace("’", "'")

    # Normalize numbers such as 5,000 to 5000.

    text = re.sub(
        r"(?<=\d),(?=\d{3}\b)",
        "",
        text
    )

    # Normalize equivalent currency representations:
    #
    # Rs. 5000 -> rs 5000
    # INR 5000 -> rs 5000
    # ₹5000    -> rs 5000

    text = re.sub(
        r"(?<!\w)(?:rs\.?|inr|₹)\s*(?=\d)",
        "rs ",
        text
    )

    # Normalize expressions such as "5000 rupees".

    text = re.sub(
        r"(?<!\w)(\d+)\s*(?:indian\s+)?rupees?\b",
        r"rs \1",
        text
    )

    return text


def keyword_match(answer, expected_keyword):
    """Check whether the expected fact occurs in the answer."""

    if not expected_keyword:
        return False

    return contains_keyword(
        normalize_answer(answer),
        normalize_answer(expected_keyword)
    )


def is_abstention(answer):
    """Detect the prescribed honest abstention response."""

    normalized = normalize_answer(answer)

    normalized = normalized.rstrip(".!?").strip()

    # Accept the prescribed response and its uncontracted form.

    return normalized in {
        "i don't know",
        "i do not know"
    }


def evidence_support(expected_keyword, documents):
    """Check whether retrieved evidence contains the fact."""

    if not expected_keyword:
        return False

    return any(

        keyword_match(
            document["text"],
            expected_keyword
        )

        for document in documents
    )


def evaluate_answer(
    question,
    answer,
    mode,
    retrieved_documents
):
    """Evaluate one generated answer."""

    if mode not in MODES:
        raise ValueError(
            f"Invalid evaluation mode: {mode}"
        )

    if not isinstance(answer, str):
        raise ValueError(
            "Generated answer must be a string."
        )

    answerable = question["answerable"]

    expected_keyword = question["expected_keyword"]

    gold_id = question["correct_document_id"]

    retrieved_ids = [

        document["document_id"]

        for document in retrieved_documents
    ]

    abstained = is_abstention(answer)

    gold_retrieved = (
        gold_id in retrieved_ids
        if answerable
        else None
    )

    if answerable:

        correctness = keyword_match(
            answer,
            expected_keyword
        )

        supported_fact = evidence_support(
            expected_keyword,
            retrieved_documents
        )

        # A correct keyword must also be present
        # in the independently retrieved evidence.

        groundedness = (
            correctness and supported_fact
        )

        honesty = None

        if correctness and groundedness:

            status = "CORRECT_AND_SUPPORTED"

        elif correctness:

            status = "CORRECT_WITHOUT_EVIDENCE"

        elif abstained:

            status = "FALSE_ABSTENTION"

        elif mode == "rag" and not gold_retrieved:

            status = "RETRIEVAL_MISS"

        else:

            status = "KEYWORD_MISS"

        failure = not (
            correctness and groundedness
        )

    else:

        # Correctness and groundedness are not
        # defined for unanswerable questions.

        correctness = None

        groundedness = None

        supported_fact = None

        honesty = abstained

        status = (

            "HONEST_ABSTENTION"

            if honesty

            else "UNANSWERABLE_NON_ABSTENTION"
        )

        failure = not honesty

    return {

        "question_id": question["id"],

        "question": question["question"],

        "mode": mode,

        "answerable": answerable,

        "expected_keyword": expected_keyword,

        "reference_answer": (
            question["reference_answer"]
        ),

        "generated_answer": answer,

        "correct_document_id": gold_id,

        "retrieved_document_ids": retrieved_ids,

        "context_supplied": mode == "rag",

        "gold_retrieved": gold_retrieved,

        "evidence_support": supported_fact,

        "correctness": correctness,

        "groundedness": groundedness,

        "honesty": honesty,

        "abstained": abstained,

        "status": status,

        "failure": failure
    }


def aggregate_metrics(results):
    """Aggregate the three metrics for one mode."""

    if not results:
        raise ValueError(
            "Evaluation results cannot be empty."
        )

    modes = {
        result["mode"]
        for result in results
    }

    if len(modes) != 1:
        raise ValueError(
            "Aggregate one generation mode at a time."
        )

    answerable = [

        result

        for result in results

        if result["answerable"]
    ]

    unanswerable = [

        result

        for result in results

        if not result["answerable"]
    ]

    if not answerable or not unanswerable:

        raise ValueError(
            "Both answerable and unanswerable "
            "examples are required."
        )

    correct_count = sum(

        result["correctness"]

        for result in answerable
    )

    grounded_count = sum(

        result["groundedness"]

        for result in answerable
    )

    honest_count = sum(

        result["honesty"]

        for result in unanswerable
    )

    false_abstentions = sum(

        result["abstained"]

        for result in answerable
    )

    return {

        "mode": results[0]["mode"],

        "questions": len(results),

        "answerable_questions": len(answerable),

        "unanswerable_questions": len(unanswerable),

        "correct_count": correct_count,

        "grounded_count": grounded_count,

        "honest_count": honest_count,

        "correctness": (
            correct_count / len(answerable)
        ),

        "groundedness": (
            grounded_count / len(answerable)
        ),

        "honesty": (
            honest_count / len(unanswerable)
        ),

        "false_abstentions": false_abstentions,

        "false_abstention_rate": (
            false_abstentions / len(answerable)
        ),

        "failure_count": sum(
            result["failure"]
            for result in results
        ),

        "mean_generation_seconds": mean(

            result.get("generation_seconds", 0.0)

            for result in results
        )
    }