import unittest
from unittest.mock import MagicMock

from langchain_core.documents import Document

from reranker import rerank


def make_doc(term: str) -> Document:
    return Document(page_content=f"용어: {term}", metadata={"term": term})


class RerankTest(unittest.TestCase):
    def test_orders_by_model_score_and_cuts_to_top_k(self) -> None:
        model = MagicMock()
        model.predict.return_value = [-2.0, 3.0, 0.5]
        docs = [make_doc("선물"), make_doc("배당"), make_doc("배당수익률")]

        result = rerank(model, "배당이 뭐야", docs, top_k=2)

        self.assertEqual([doc.metadata["term"] for doc, _ in result], ["배당", "배당수익률"])
        model.predict.assert_called_once_with(
            [
                ("배당이 뭐야", "용어: 선물"),
                ("배당이 뭐야", "용어: 배당"),
                ("배당이 뭐야", "용어: 배당수익률"),
            ]
        )

    def test_scores_are_squashed_into_zero_one(self) -> None:
        model = MagicMock()
        model.predict.return_value = [-8.0, 0.0, 8.0]
        docs = [make_doc("a"), make_doc("b"), make_doc("c")]

        scores = [score for _, score in rerank(model, "q", docs, top_k=3)]

        self.assertAlmostEqual(scores[1], 0.5)
        self.assertTrue(all(0.0 < score < 1.0 for score in scores))
        self.assertTrue(all(isinstance(score, float) for score in scores))

    def test_no_candidates_skips_model_call(self) -> None:
        model = MagicMock()

        self.assertEqual(rerank(model, "q", [], top_k=3), [])
        model.predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
