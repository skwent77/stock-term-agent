"""Chroma에서 가져온 후보를 cross-encoder로 다시 정렬한다."""

from __future__ import annotations

import math
from typing import Any

from langchain_core.documents import Document

RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# 용어가 47개뿐인데 임베딩 검색만으로는 정답이 40위 밖으로 밀리는 질의가 있다
# ("배당이 뭐야" → 배당 43위). 그래서 후보를 사실상 전부 넘긴다.
# 용어 수가 이 값을 넘어가면 재현율부터 다시 재볼 것.
CANDIDATE_K = 50


def create_reranker() -> Any:
    # torch 로딩이 무거워서 실제로 쓸 때만 import한다.
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, device="cpu")


def rerank(
    reranker: Any,
    query: str,
    documents: list[Document],
    top_k: int,
) -> list[tuple[Document, float]]:
    """(문서, 점수) 목록을 점수 내림차순으로 top_k개 돌려준다.

    점수는 코사인 유사도가 아니라 모델 logit에 sigmoid를 씌운 0~1 관련도다.
    """
    if not documents:
        return []

    logits = reranker.predict([(query, doc.page_content) for doc in documents])
    scored = [
        (doc, 1.0 / (1.0 + math.exp(-float(logit))))
        for doc, logit in zip(documents, logits)
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]
