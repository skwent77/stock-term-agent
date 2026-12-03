import os
import unittest
from unittest.mock import MagicMock, patch

from reranker import MIN_RELEVANCE
from web_chat_service import StockTermChatService


class StockTermChatServiceTest(unittest.TestCase):
    @patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"})
    @patch("web_chat_service.anthropic.Anthropic")
    @patch("web_chat_service.retrieve", return_value=[])
    def test_question_without_grounds_is_refused_before_model_call(
        self,
        retrieve,
        anthropic_class,
    ) -> None:
        service = StockTermChatService()
        service._vectorstore = MagicMock()
        service._reranker = MagicMock()

        result = service.answer("오늘 날씨 어때")

        self.assertEqual(result["sources"], [])
        self.assertIn("근거가 없어", result["answer"])
        self.assertEqual(retrieve.call_args.kwargs["min_score"], MIN_RELEVANCE)
        anthropic_class.assert_not_called()


if __name__ == "__main__":
    unittest.main()
