import tempfile
import unittest
from pathlib import Path

from rag_chatbot import FALLBACK_ANSWER, PolicyRetriever, answer_query


class PolicyChatbotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.policy_directory = Path(self.temporary_directory.name)
        (self.policy_directory / "refunds.md").write_text(
            "Customers may return eligible items within 30 days of delivery. "
            "Refunds are issued to the original payment method.",
            encoding="utf-8",
        )
        (self.policy_directory / "shipping.txt").write_text(
            "Standard delivery takes 3 to 5 business days.",
            encoding="utf-8",
        )
        self.retriever = PolicyRetriever(self.policy_directory)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_returns_matching_policy_passage_and_source(self) -> None:
        answer, sources = answer_query("What is the refund period?", self.retriever)

        self.assertIn("within 30 days", answer)
        self.assertEqual(["refunds.md"], sources)

    def test_expands_common_policy_synonym(self) -> None:
        answer, sources = answer_query("How long does shipping take?", self.retriever)

        self.assertIn("3 to 5 business days", answer)
        self.assertEqual(["shipping.txt"], sources)

    def test_returns_required_fallback_when_no_policy_matches(self) -> None:
        answer, sources = answer_query(
            "Can I exchange a product at a physical store?", self.retriever
        )

        self.assertEqual(FALLBACK_ANSWER, answer)
        self.assertEqual([], sources)

    def test_empty_policy_directory_uses_required_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as empty_directory:
            retriever = PolicyRetriever(empty_directory)

            self.assertEqual(
                (FALLBACK_ANSWER, []),
                answer_query("What are the store hours?", retriever),
            )

    def test_validates_search_options(self) -> None:
        with self.assertRaises(ValueError):
            self.retriever.search("refund", limit=0)


if __name__ == "__main__":
    unittest.main()
