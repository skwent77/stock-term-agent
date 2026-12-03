import unittest
from unittest.mock import MagicMock

from langchain_core.documents import Document

from rag_chat import ask_claude, build_context, retrieve
from reranker import CANDIDATE_K


class RagChatRetrievalTest(unittest.TestCase):
    def test_retrieve_preserves_document_content_and_trace_metadata(self) -> None:
        vectorstore = MagicMock()
        vectorstore.similarity_search_with_relevance_scores.return_value = [
            (
                Document(
                    id="stock-term-per",
                    page_content=(
                        "용어: PER\n영문: Price Earnings Ratio\n"
                        "정의: 주가를 주당순이익으로 나눈 값입니다."
                    ),
                    metadata={
                        "term": "PER",
                        "english": "Price Earnings Ratio",
                        "category": "주요 지표",
                        "source_name": "stock_terms.json",
                        "data_version": "legacy-v1",
                    },
                ),
                0.91,
            )
        ]

        result = retrieve(vectorstore, "이익 대비 주가", top_k=1)

        self.assertEqual(result[0]["term"], "PER")
        self.assertIn("정의: 주가를", result[0]["content"])
        self.assertEqual(result[0]["source_name"], "stock_terms.json")
        self.assertEqual(result[0]["data_version"], "legacy-v1")
        self.assertEqual(result[0]["score"], 0.91)

    def test_retrieve_with_reranker_reorders_wider_candidate_pool(self) -> None:
        def doc(term: str) -> Document:
            return Document(
                page_content=f"용어: {term}",
                metadata={
                    "term": term,
                    "english": term,
                    "category": "기본 개념",
                    "source_name": "stock_terms.json",
                    "data_version": "legacy-v1",
                },
            )

        vectorstore = MagicMock()
        vectorstore.similarity_search.return_value = [doc("선물"), doc("배당")]
        reranker = MagicMock()
        reranker.predict.return_value = [-3.0, 4.0]

        result = retrieve(vectorstore, "배당이 뭐야", top_k=1, reranker=reranker)

        vectorstore.similarity_search.assert_called_once_with("배당이 뭐야", k=CANDIDATE_K)
        vectorstore.similarity_search_with_relevance_scores.assert_not_called()
        self.assertEqual([item["term"] for item in result], ["배당"])
        self.assertGreater(result[0]["score"], 0.9)
        self.assertEqual(result[0]["source_name"], "stock_terms.json")

    def test_retrieve_drops_results_below_min_score(self) -> None:
        def doc(term: str) -> Document:
            return Document(
                page_content=f"용어: {term}",
                metadata={
                    "term": term,
                    "english": term,
                    "category": "기본 개념",
                    "source_name": "stock_terms.json",
                    "data_version": "legacy-v1",
                },
            )

        vectorstore = MagicMock()
        vectorstore.similarity_search_with_relevance_scores.return_value = [
            (doc("ROE"), 0.84),
            (doc("당기순이익"), 0.05),
        ]

        kept = retrieve(vectorstore, "자기자본 대비 이익", top_k=2, min_score=0.15)
        everything = retrieve(vectorstore, "자기자본 대비 이익", top_k=2)

        self.assertEqual([item["term"] for item in kept], ["ROE"])
        self.assertEqual(len(everything), 2)

    def test_prompt_limits_answer_to_term_data(self) -> None:
        client = MagicMock()
        client.messages.create.return_value.content = [MagicMock(text="답변")]

        ask_claude(client, "PER이 뭐야?", "[PER] 정의: ...")

        system = client.messages.create.call_args.kwargs["system"]
        self.assertIn("만 근거로", system)
        self.assertNotIn("제 데이터에는 없지만", system)

    def test_context_contains_retrieved_content_and_provenance(self) -> None:
        context = build_context(
            [
                {
                    "term": "PER",
                    "english": "Price Earnings Ratio",
                    "category": "주요 지표",
                    "content": "정의: 주가를 주당순이익으로 나눈 값입니다.",
                    "source_name": "stock_terms.json",
                    "data_version": "legacy-v1",
                    "score": 0.91,
                }
            ]
        )

        self.assertIn("정의: 주가를 주당순이익으로", context)
        self.assertIn("출처: stock_terms.json", context)
        self.assertIn("데이터 버전: legacy-v1", context)


if __name__ == "__main__":
    unittest.main()
