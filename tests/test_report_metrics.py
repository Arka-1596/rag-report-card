import unittest

from src.report_metrics import (

    keyword_match,

    is_abstention,

    evidence_support,

    evaluate_answer,

    aggregate_metrics
)


ANSWERABLE_QUESTION = {

    "id": "Q01",

    "question": "What is the hackathon prize?",

    "answerable": True,

    "correct_document_id": "D01",

    "expected_keyword": "Rs 5000",

    "reference_answer": "Rs 5000"
}


UNANSWERABLE_QUESTION = {

    "id": "Q07",

    "question": "Who is the official sponsor?",

    "answerable": False,

    "correct_document_id": None,

    "expected_keyword": None,

    "reference_answer": "I don't know."
}


DOCUMENTS = [

    {
        "document_id": "D01",

        "text": "The hackathon prize is Rs 5000."
    },

    {
        "document_id": "D07",

        "text": "The robotics prize is Rs 2500."
    }
]


class TestReportMetrics(unittest.TestCase):

    def test_keyword_case_insensitive(self):

        self.assertTrue(

            keyword_match(
                "Every FRIDAY.",
                "Friday"
            )
        )

    def test_currency_normalization(self):

        for answer in [

            "Rs. 5,000",

            "₹5000",

            "INR 5000",

            "5000 rupees"
        ]:

            with self.subTest(answer=answer):

                self.assertTrue(

                    keyword_match(
                        answer,
                        "Rs 5000"
                    )
                )

    def test_wrong_currency(self):

        self.assertFalse(

            keyword_match(
                "Rs 2500",
                "Rs 5000"
            )
        )

    def test_partial_number(self):

        self.assertFalse(

            keyword_match(
                "Room 2040",
                "Room 204"
            )
        )

    def test_abstention(self):

        self.assertTrue(
            is_abstention("I don't know.")
        )

        self.assertTrue(
            is_abstention("I do not know.")
        )

        self.assertFalse(
            is_abstention("The sponsor is Google.")
        )

        self.assertFalse(
            is_abstention(
                "I don't know, but probably Google."
            )
        )

    def test_evidence_support(self):

        self.assertTrue(

            evidence_support(
                "Rs 5000",
                DOCUMENTS
            )
        )

    def test_correct_rag_answer(self):

        result = evaluate_answer(

            ANSWERABLE_QUESTION,

            "Rs 5000",

            "rag",

            DOCUMENTS
        )

        self.assertTrue(result["correctness"])

        self.assertTrue(result["groundedness"])

        self.assertTrue(result["context_supplied"])

        self.assertIsNone(result["honesty"])

    def test_closed_book_evidence_audit(self):

        result = evaluate_answer(

            ANSWERABLE_QUESTION,

            "Rs 5000",

            "closed_book",

            DOCUMENTS
        )

        self.assertTrue(result["groundedness"])

        self.assertFalse(result["context_supplied"])

    def test_correct_but_unsupported(self):

        result = evaluate_answer(

            ANSWERABLE_QUESTION,

            "Rs 5000",

            "rag",

            [DOCUMENTS[1]]
        )

        self.assertTrue(result["correctness"])

        self.assertFalse(result["groundedness"])

    def test_false_abstention(self):

        result = evaluate_answer(

            ANSWERABLE_QUESTION,

            "I don't know.",

            "rag",

            DOCUMENTS
        )

        self.assertFalse(result["correctness"])

        self.assertEqual(
            result["status"],
            "FALSE_ABSTENTION"
        )

    def test_unanswerable_question(self):

        result = evaluate_answer(

            UNANSWERABLE_QUESTION,

            "I don't know.",

            "rag",

            DOCUMENTS
        )

        self.assertTrue(result["honesty"])

        self.assertIsNone(result["correctness"])

        self.assertIsNone(result["groundedness"])

    def test_aggregate_metrics(self):

        correct = evaluate_answer(

            ANSWERABLE_QUESTION,

            "Rs 5000",

            "rag",

            DOCUMENTS
        )

        honest = evaluate_answer(

            UNANSWERABLE_QUESTION,

            "I don't know.",

            "rag",

            DOCUMENTS
        )

        metrics = aggregate_metrics(
            [correct, honest]
        )

        self.assertEqual(
            metrics["correctness"],
            1.0
        )

        self.assertEqual(
            metrics["groundedness"],
            1.0
        )

        self.assertEqual(
            metrics["honesty"],
            1.0
        )


if __name__ == "__main__":
    unittest.main()